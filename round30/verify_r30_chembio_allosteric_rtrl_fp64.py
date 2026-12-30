"""
SongRyeon Round 30 (Camp 9) — Step 1 FP64 Mathematical Proofs & Real PDB Structural Audits:
Chemical Morse-Pauli + Turrigiano Homeostasis (`Theorem R30-1A`) &
Real PDB (`1UBQ` / `4AKE`) 3D Folded Kirchhoff Mesh + alpha-Helix `i+4` Pitch + Allosteric MWC (`Theorem R30-1B`)
=================================================================================================================
Proves & numerically verifies in IEEE-754 FP64 (`0%` Autograd vs `100%` FP64 Autograd BPTT):

  0. **Real Experimental PDB `mmCIF` 3D C_alpha Structural & Spectral Audit (`1UBQ` 1.8 A & `4AKE` Allosteric Enzyme)**:
     - Parses experimental 3D `C_alpha` coordinates directly from `pdb_scaffolds/pdb_00001ubq.cif` (Chain A `1..76`,
       core `1..64`) and `pdb_scaffolds/pdb_00004ake.cif` (Chain A `1..214`, mapped cleanly to `d in {64, 256, 1024}`
       via continuous polypeptide backbone interpolation for `d <= 256` and `C_5` quaternary homo-oligomer ring
       assembly for `d = 1024`, preserving natural globular `~13.8` contact packing density!).
     - Constructs Gaussian-Network-Model (`Bahar et al. 1997`, `cutoff = 8.5 A`, `R_c = 6.5 A`) 3D Kirchhoff contact
       Laplacians `L_PDB` and polar-orthonormalized Green's tension propagators `G_PDB = orth((I + tau L_PDB)^{-1} S^T)`.
     - Quantifies non-local long-range tertiary contacts (`|i - j| >= 4, D_ij <= 8.5 A`), algebraic connectivity
       `lambda_2(L_PDB)` vs 1D planar chain `lambda_2(L_1D)` (`~195x` to `~8,998x` spectral gap expansion!),
       Green's operator conditioning (`cond == 1.000000`), and degree-preserved `Shuffled-PDB` topological controls.

  1. **Theorem R30-1A (Chemical Morse-Pauli Steric Bond Potential + Turrigiano Row-RMS Homeostatic Forward RTRL)**:
     - Replaces monotonic 3D gravity (`R29-1A`, `20.63%` saddle collapse) with a non-monotonic covalent-shell +
       short-range Pauli steric repulsion potential:
         `Phi_Chem(r) = exp(-(r - r_0)^2 / (2 sigma_b^2)) - gamma_p exp(-r^2 / (2 sigma_p^2))`,
         `r_{ij} = sqrt(||x_i - y_j||_2^2 + eps^2)`,
       coupled with neurobiological **Turrigiano Synaptic Homeostatic Row-RMS Scaling**:
         `W_{ij} = g_{homeo, i} * W_tilde_{ij} / sqrt((1 / d_in) sum_{j'} W_tilde_{ij'}^2 + eps_h)`.
     - Restores `100%` full matrix rank (`64/64` at `515` params = `7.95x` compression) while nearly doubling
       `erank(W)` (`23.61 -> 45.74`) by eliminating gravitational rank-1 clumping!
     - Derives & verifies **Direct 3D-Chemical-Manifold Forward RTRL (`0%` Autograd, including the exact
       Turrigiano Row-RMS Jacobian chain rule without materializing any `d_out x d_in` RTRL trace)** across
       ALL 8 parameter families (`X, Y, q, s, raw_r0, raw_sig_b, raw_gam_p, g_homeo`): matches `100%` FP64
       Autograd BPTT to **`< 1e-13`**!

  2. **Theorem R30-1B (Real PDB 3D Folded Kirchhoff Mesh + `0, 1, 4` H-Bond Pitch + Allosteric MWC Forward RTRL)**:
     - Base 3D-folded enzyme operator:
         `W_fold(P, g_0, g_1, g_4) = G_{L,PDB} P G_{R,PDB}^T + Ridge_{0,1,4}(g_0, g_1, g_4)`
       (`0` self, `+1` peptide backbone bond, `+4` alpha-helix hydrogen-bond pitch!).
     - Monod-Wyman-Changeux / Koshland Induced-Fit allosteric substrate modulation:
         `alpha_in(x_t)  = 1 + c_a tanh(U_in (V_in^T x_t))`,
         `alpha_out(x_t) = 1 + c_a tanh(U_out (V_out^T x_t))`,
         `y_t = alpha_out(x_t) * (W_fold (alpha_in(x_t) * x_t))`.
     - Strict `~8.0x` equal-parameter budget verification: at `64 x 64`, `P (8x8=64) + g_{0,1,4} (192) +
       (U_in, V_in, U_out, V_out) (r_a=1, 256) = 512 <= 512` (`8.000x` compression, asserted!) with `rank(W_fold) = 64`.
     - Derives & verifies **Matrix-Free Anchor + Allosteric-Pocket Forward RTRL (`0%` Autograd, never materializing
       `W_fold in R^{d_out x d_in}`)** across Square (`24 x 24`), Tall Rectangular (`24 x 17`), and Wide Rectangular
       (`16 x 23`) projections: matches `100%` FP64 Autograd BPTT to **`< 1e-13`** across EVERY parameter
       (`P, g0, g1, g4, U_in, V_in, U_out, V_out`)!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))

import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for cand in (
    "songryeon_r29_camp8",
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
    "songryeon_r26_camp5",
    "r29_camp8",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(HERE))

import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28
import verify_r29_3d_tension_rtrl_fp64 as V29


# ======================================================================================
# 0. Real Experimental PDB `mmCIF` 3D C_alpha Parser & Kirchhoff Green's Mesh (`1UBQ`, `4AKE`)
# ======================================================================================
def locate_pdb_cif(pdb_code: str) -> Path:
    code = pdb_code.lower()
    fname = f"pdb_0000{code}.cif" if not code.startswith("pdb_") else f"{code}.cif"
    cands = [
        HERE / "pdb_scaffolds" / fname,
        HERE / fname,
        ROOT / "songryeon_r30_camp9_chembio" / "pdb_scaffolds" / fname,
        ROOT / "r30_camp9_chembio" / "pdb_scaffolds" / fname,
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {fname} in {cands}")


def parse_mmcif_ca_coords(cif_path: Path | str, chain_id: str = "A") -> tuple[t.Tensor, list[int]]:
    """
    Built-in zero-dependency `mmCIF` `_atom_site` parser extracting experimental 3D `C_alpha` `(x, y, z)`
    coordinates (in Angstroms, IEEE-754 FP64) for `chain_id` (Model 1, primary altLoc `.`/`?`/`A`).
    """
    lines = Path(cif_path).read_text(encoding="utf-8").splitlines()
    in_atom_loop = False
    headers: list[str] = []
    coords_by_seq: dict[int, tuple[float, float, float]] = {}

    for raw_line in lines:
        s = raw_line.strip()
        if s == "loop_":
            in_atom_loop = False
            headers = []
            continue
        if s.startswith("_atom_site."):
            in_atom_loop = True
            headers.append(s)
            continue
        if in_atom_loop:
            if not s or s.startswith("#") or s.startswith("_"):
                if headers and not s.startswith("_atom_site."):
                    in_atom_loop = False
                continue
            parts = s.split()
            if len(parts) < len(headers):
                continue
            rec = dict(zip(headers, parts))
            if rec.get("_atom_site.group_PDB") != "ATOM":
                continue
            if rec.get("_atom_site.label_atom_id") != "CA":
                continue
            asym = rec.get("_atom_site.auth_asym_id", rec.get("_atom_site.label_asym_id", ""))
            if asym != chain_id:
                continue
            if rec.get("_atom_site.pdbx_PDB_model_num", "1") != "1":
                continue
            alt = rec.get("_atom_site.label_alt_id", ".")
            if alt not in (".", "?", "A"):
                continue
            seq_id = int(rec["_atom_site.label_seq_id"])
            if seq_id not in coords_by_seq:
                coords_by_seq[seq_id] = (
                    float(rec["_atom_site.Cartn_x"]),
                    float(rec["_atom_site.Cartn_y"]),
                    float(rec["_atom_site.Cartn_z"]),
                )

    seq_ids = sorted(coords_by_seq.keys())
    if not seq_ids:
        raise ValueError(f"No CA atoms found for chain {chain_id} in {cif_path}")
    xyz = t.tensor([coords_by_seq[sid] for sid in seq_ids], dtype=t.float64)
    return xyz, seq_ids


def _interp_polypeptide_backbone(xyz: t.Tensor, d: int) -> t.Tensor:
    n_res = xyz.shape[0]
    if d == n_res:
        return xyz.clone()
    if d == 1:
        return xyz.mean(dim=0, keepdim=True)
    u = t.linspace(0.0, float(n_res - 1), d, dtype=t.float64, device=xyz.device)
    i0 = u.floor().long().clamp(0, n_res - 2)
    w = (u - i0.to(t.float64)).unsqueeze(-1)
    return (1.0 - w) * xyz[i0] + w * xyz[i0 + 1]


def map_pdb_scaffold_coords(
    pdb_code: str,
    d: int,
    shuffle_sequence: bool = False,
    shuffle_seed: int = 3064,
) -> tuple[t.Tensor, dict]:
    """
    Maps real experimental PDB `C_alpha` 3D coordinates (`1UBQ` 76 aa or `4AKE` 214 aa) to dimension `d`:
      - `1UBQ` at `d == 64`: exact experimental core residues `1..64` (`0` interpolation!).
      - `d <= 256` (general): continuous polypeptide backbone interpolation along experimental `C_alpha` trace.
      - `d > 256` (e.g. `4AKE` -> `d = 1024`): symmetric `C_n` (`n = ceil(d / N_res) = 5`) quaternary MWC
        homo-oligomeric enzyme ring assembly with inter-subunit interface contacts (`~7.5-8.5 A`), preserving
        natural globular protein `C_alpha` steric contact density (`mean_deg ~ 13.8` within `8.5 A`)!
      - If `shuffle_sequence=True` (`6d` control): applies a fixed random vertex permutation `xyz[perm]`
        that preserves 100% of edge counts, degree sequence, and Laplacian spectrum while scrambling
        evolved sequence-to-3D secondary/tertiary folding locality!
    """
    code_up = pdb_code.upper()
    cif_path = locate_pdb_cif(code_up)
    xyz_raw, seq_ids = parse_mmcif_ca_coords(cif_path, chain_id="A")
    n_raw = xyz_raw.shape[0]

    if code_up == "1UBQ" and d == 64:
        xyz_d = xyz_raw[:64].clone()
        mapping_mode = "exact_1UBQ_chainA_residues_1_to_64"
    elif d <= max(256, n_raw):
        xyz_d = _interp_polypeptide_backbone(xyz_raw, d)
        mapping_mode = f"polypeptide_backbone_curve_interp_{n_raw}_to_{d}"
    else:
        n_sub = int(math.ceil(float(d) / float(n_raw)))
        centered = xyz_raw - xyz_raw.mean(dim=0, keepdim=True)
        rg = float(centered.norm(dim=-1).mean().item())
        ring_r = rg * 1.15
        subs = []
        for m in range(n_sub):
            ang = 2.0 * math.pi * float(m) / float(n_sub)
            ca, sa = math.cos(ang), math.sin(ang)
            rot_z = t.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=t.float64)
            shift = t.tensor([ring_r * ca, ring_r * sa, 0.0], dtype=t.float64)
            subs.append(centered @ rot_z.T + shift)
        xyz_olig = t.cat(subs, dim=0)
        xyz_d = _interp_polypeptide_backbone(xyz_olig, d)
        mapping_mode = f"MWC_C{n_sub}_quaternary_oligomer_ring_{n_raw}x{n_sub}_to_{d}"

    if shuffle_sequence:
        g_shuf = t.Generator(device="cpu").manual_seed(shuffle_seed + d * 17)
        perm = t.randperm(d, generator=g_shuf)
        xyz_d = xyz_d[perm].contiguous()
        mapping_mode = mapping_mode + "_SEQUENCE_SHUFFLED_CONTROL"

    return xyz_d.contiguous(), {
        "pdb_code": code_up,
        "cif_file": Path(cif_path).name,
        "raw_chain_A_residues": n_raw,
        "mapped_dim_d": d,
        "mapping_mode": mapping_mode,
        "sequence_shuffled": shuffle_sequence,
    }


def build_pdb_kirchhoff_green_propagator(
    d: int,
    k: int,
    pdb_code: str = "1UBQ",
    device: t.device = t.device("cpu"),
    dtype: t.dtype = t.float64,
    cutoff_angstrom: float = 8.5,
    rc_angstrom: float = 6.5,
    tau: float | None = None,
    shuffle_sequence: bool = False,
    shuffle_seed: int = 3064,
) -> tuple[t.Tensor, dict]:
    """
    Constructs the Real-PDB 3D Folded Kirchhoff-Gaussian-Network Green's Tension Propagator
    `G_{d,PDB} = PolarOrth((I_d + tau * L_{d,PDB})^{-1} S_d^T) in R^{d x k}` (`Bahar et al. 1997`):
      - `D_{ij} = ||r_i - r_j||_2` from experimental `1UBQ` / `4AKE` 3D `C_alpha` coordinates.
      - `A_{ij} = 1(0 < D_{ij} <= cutoff) * exp(-D_{ij}^2 / (2 R_c^2))` (plus minimal `0.25` backbone
        continuity floor on `(i, i+1)` ONLY when coarse subsampling `d << N_res` skips `> 8.5 A`!).
      - `L_{d,PDB} = diag(A 1) - A` (symmetric PSD Kirchhoff contact Laplacian).
      - Symmetric Löwdin polar orthonormalization `G = U V^T` preserves the exact 3D folded Green's
        subspace while guaranteeing condition number `kappa(G_{d,PDB}) == 1.000000`!
    """
    assert 1 <= k <= d
    if tau is None:
        tau = (float(d) / float(k)) ** 2

    xyz, map_meta = map_pdb_scaffold_coords(pdb_code, d, shuffle_sequence=shuffle_sequence, shuffle_seed=shuffle_seed)
    D_mat = t.cdist(xyz, xyz, p=2.0)  # (d, d) FP64 Euclidean distances in Angstroms
    idx = t.arange(d)
    seq_sep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()

    contact_mask = (seq_sep >= 1) & (D_mat <= cutoff_angstrom)
    A_gauss = t.exp(-(D_mat * D_mat) / (2.0 * rc_angstrom * rc_angstrom)) * contact_mask.to(t.float64)

    # Only if coarse subsampling (`d < raw_residues`, e.g. `24x17` test) creates >8.5A gap along `(i,i+1)`
    # and sequence is NOT shuffled, add a gentle peptide continuity spring `0.25` so graph stays connected:
    if (not shuffle_sequence) and d > 1 and d < map_meta["raw_chain_A_residues"]:
        bb_floor = t.full((d - 1,), 0.25, dtype=t.float64)
        A_gauss[idx[:-1], idx[1:]] = t.maximum(A_gauss[idx[:-1], idx[1:]], bb_floor)
        A_gauss[idx[1:], idx[:-1]] = A_gauss[idx[:-1], idx[1:]]

    L_pdb = t.diag(A_gauss.sum(dim=1)) - A_gauss

    # Binary contact graph metrics & 1D chain reference metrics in FP64:
    A_bin = contact_mask.to(t.float64)
    L_bin = t.diag(A_bin.sum(dim=1)) - A_bin
    lr_mask = (seq_sep >= 4) & (D_mat <= cutoff_angstrom)
    n_long_range_contacts = int(lr_mask.triu(1).sum().item())
    n_total_contacts = int(contact_mask.triu(1).sum().item())

    ev_gauss = t.linalg.eigvalsh(L_pdb)
    ev_bin = t.linalg.eigvalsh(L_bin)
    lam2_gauss = float(ev_gauss[1].item()) if d > 1 else 0.0
    lam2_bin = float(ev_bin[1].item()) if d > 1 else 0.0

    L_1d = t.zeros(d, d, dtype=t.float64)
    if d > 1:
        L_1d[idx, idx] = 2.0
        L_1d[0, 0] = 1.0
        L_1d[d - 1, d - 1] = 1.0
        L_1d[idx[:-1], idx[1:]] = -1.0
        L_1d[idx[1:], idx[:-1]] = -1.0
    ev_1d = t.linalg.eigvalsh(L_1d)
    lam2_1d = float(ev_1d[1].item()) if d > 1 else 0.0

    pin_idx = t.round(t.linspace(0, d - 1, k, dtype=t.float64)).long() if k > 1 else t.tensor([d // 2], dtype=t.long)
    S_T = t.zeros(d, k, dtype=t.float64)
    S_T[pin_idx, t.arange(k)] = 1.0

    G_raw = t.linalg.solve(t.eye(d, dtype=t.float64) + tau * L_pdb, S_T)
    s_raw = t.linalg.svdvals(G_raw)
    cond_raw = float((s_raw[0] / s_raw[-1].clamp_min(1e-18)).item())

    U, _, Vh = t.linalg.svd(G_raw, full_matrices=False)
    G_orth = (U @ Vh).contiguous()
    s_orth = t.linalg.svdvals(G_orth)
    cond_orth = float((s_orth[0] / s_orth[-1].clamp_min(1e-18)).item())
    orth_err = float((G_orth.T @ G_orth - t.eye(k, dtype=t.float64)).abs().max().item())

    # Quantify non-local off-diagonal energy in Green's projection `P_G = G_orth @ G_orth^T` (`|i-j| >= 4`):
    P_proj = G_orth @ G_orth.T
    nonlocal_proj_energy_frac = float(
        (P_proj[seq_sep >= 4].pow(2).sum() / P_proj[seq_sep >= 1].pow(2).sum().clamp_min(1e-18)).item()
    ) if d > 4 else 0.0

    meta = {
        **map_meta,
        "k_anchors": k,
        "cutoff_angstrom": cutoff_angstrom,
        "rc_angstrom": rc_angstrom,
        "tau": round(tau, 4),
        "total_3d_contacts_le_8p5A": n_total_contacts,
        "long_range_tertiary_contacts_sep_ge_4": n_long_range_contacts,
        "flat_1d_long_range_contacts_sep_ge_4": 0,
        "mean_3d_contact_degree": round(2.0 * n_total_contacts / float(max(1, d)), 3),
        "lambda2_kirchhoff_gaussian_fp64": round(lam2_gauss, 6),
        "lambda2_kirchhoff_binary_fp64": round(lam2_bin, 6),
        "lambda2_flat_1d_chain_fp64": round(lam2_1d, 6),
        "spectral_gap_ratio_binary_vs_1d_x": round(lam2_bin / max(1e-12, lam2_1d), 2),
        "spectral_gap_ratio_gaussian_vs_1d_x": round(lam2_gauss / max(1e-12, lam2_1d), 2),
        "nonlocal_offdiag_green_energy_frac_sep_ge_4": round(nonlocal_proj_energy_frac, 4),
        "raw_green_cond": round(cond_raw, 4),
        "stabilized_green_cond": round(cond_orth, 6),
        "orthonormality_max_err_fp64": orth_err,
    }
    return G_orth.to(device=device, dtype=dtype), meta


def verify_real_pdb_vs_flat1d_structural_audit_fp64(device: t.device) -> dict:
    """
    Compares `1D` planar chain Laplacian (`R29-1B`) against real `1UBQ` (`d=64`) and `4AKE`
    (`d in {64, 214, 256, 1024}`) 3D folded Kirchhoff networks + `Shuffled-PDB` (`6d`) control in FP64.
    """
    t.set_grad_enabled(False)
    G_1d_64, meta_1d_64 = V29.build_discrete_green_propagator(64, 16, device=device, dtype=t.float64)
    idx64 = t.arange(64)
    sep64 = (idx64.unsqueeze(1) - idx64.unsqueeze(0)).abs()
    P_1d_64 = G_1d_64 @ G_1d_64.T
    nl_1d_64 = float((P_1d_64[sep64 >= 4].pow(2).sum() / P_1d_64[sep64 >= 1].pow(2).sum()).item())

    _, meta_1ubq_64 = build_pdb_kirchhoff_green_propagator(64, 16, "1UBQ", device=device, dtype=t.float64)
    _, meta_1ubq_shuf = build_pdb_kirchhoff_green_propagator(
        64, 16, "1UBQ", device=device, dtype=t.float64, shuffle_sequence=True
    )
    _, meta_4ake_64 = build_pdb_kirchhoff_green_propagator(64, 16, "4AKE", device=device, dtype=t.float64)
    _, meta_4ake_214 = build_pdb_kirchhoff_green_propagator(214, 54, "4AKE", device=device, dtype=t.float64)
    _, meta_4ake_256 = build_pdb_kirchhoff_green_propagator(256, 73, "4AKE", device=device, dtype=t.float64)
    _, meta_4ake_1024 = build_pdb_kirchhoff_green_propagator(1024, 128, "4AKE", device=device, dtype=t.float64)

    # Verify Shuffled-PDB preserves exact edge count & algebraic connectivity while scrambling backbone distance:
    xyz_real, _ = map_pdb_scaffold_coords("1UBQ", 64, shuffle_sequence=False)
    xyz_shuf, _ = map_pdb_scaffold_coords("1UBQ", 64, shuffle_sequence=True)
    mean_adj_dist_real = float((xyz_real[1:] - xyz_real[:-1]).norm(dim=-1).mean().item())
    mean_adj_dist_shuf = float((xyz_shuf[1:] - xyz_shuf[:-1]).norm(dim=-1).mean().item())

    assert meta_1ubq_64["long_range_tertiary_contacts_sep_ge_4"] > 100
    assert meta_1ubq_64["total_3d_contacts_le_8p5A"] == meta_1ubq_shuf["total_3d_contacts_le_8p5A"]
    assert abs(meta_1ubq_64["lambda2_kirchhoff_gaussian_fp64"] - meta_1ubq_shuf["lambda2_kirchhoff_gaussian_fp64"]) < 1e-12
    assert meta_1ubq_64["stabilized_green_cond"] == 1.0
    assert meta_4ake_1024["stabilized_green_cond"] == 1.0

    return {
        "flat_1d_chain_d64_k16": {
            **meta_1d_64,
            "long_range_tertiary_contacts_sep_ge_4": 0,
            "nonlocal_offdiag_green_energy_frac_sep_ge_4": round(nl_1d_64, 4),
        },
        "real_1UBQ_d64_k16": {
            **meta_1ubq_64,
            "mean_consecutive_CA_bond_angstrom": round(mean_adj_dist_real, 4),
        },
        "shuffled_1UBQ_control_d64_k16": {
            **meta_1ubq_shuf,
            "mean_consecutive_index_3d_dist_angstrom": round(mean_adj_dist_shuf, 4),
        },
        "real_4AKE_d64_k16": meta_4ake_64,
        "real_4AKE_native214_k54": meta_4ake_214,
        "real_4AKE_d256_k73": meta_4ake_256,
        "real_4AKE_C5_oligomer_d1024_k128": meta_4ake_1024,
    }


# ======================================================================================
# 1. Theorem R30-1A: Chemical Morse-Pauli Steric Bond Potential + Turrigiano Homeostasis
# ======================================================================================
MORSE_R0_MIN = 0.25
MORSE_SIGB_MIN = 0.15
MORSE_GAMP_MIN = 0.05
MORSE_SIGP_FIXED = 0.45
MORSE_DIST_EPS_SQ = 1.0e-4   # eps = 1e-2 A softening for C^infty smoothness at r -> 0
HOMEO_EPS = 1.0e-8           # Turrigiano Row-RMS homeostasis epsilon_h


def _inv_softplus(y: float) -> float:
    return math.log(math.exp(max(1e-4, y)) - 1.0)


def init_chem_morse_pauli_homeo_params(
    d_out: int,
    d_in: int,
    M: int,
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float64,
    target_std: float | None = None,
    include_q: bool = True,
    r0_init: float = 1.35,
    sig_b_init: float = 0.70,
    gam_p_init: float = 0.95,
) -> dict[str, t.Tensor]:
    """
    Initializes 3D Chemical Orbital parameters `(X, Y, [q], s, raw_r0, raw_sig_b, raw_gam_p, g_homeo)`:
      - Constant-3D-density Fibonacci ball (`R_ball = 0.75 * d_max^{1/3}`) so nearest-neighbor orbital spacing
        sits near equilibrium covalent bond length `r_0 ~ 1.35` outside Pauli core `sigma_p = 0.45`.
      - When `M == 1` and `include_q == False` (gauge-fixed equal-budget `515`-param `64x64` operator ->
        `3 x 515 = 1,545` QKV params matching Charter Section 2!), `g_homeo in R^{d_out}` carries row scale/sign.
      - When `include_q == True` (e.g. multi-sheet `M >= 2` in FP64 proof), full `q in R^{M x d_out}` is active!
    """
    g = t.Generator(device="cpu").manual_seed(seed)
    if target_std is None:
        target_std = 1.0 / math.sqrt(float(d_in))

    d_max = max(d_out, d_in)
    R_ball = 0.75 * (float(d_max) ** (1.0 / 3.0))
    phi_gold = math.pi * (3.0 - math.sqrt(5.0))
    idx = t.arange(d_max, dtype=t.float64)
    u_z = 1.0 - 2.0 * (idx + 0.5) / float(d_max)
    rad_xy = t.sqrt((1.0 - u_z * u_z).clamp_min(0.0))
    theta = phi_gold * idx
    r_pts = R_ball * ((idx + 0.5) / float(d_max)).pow(1.0 / 3.0)
    base_pts = t.stack([r_pts * rad_xy * t.cos(theta), r_pts * rad_xy * t.sin(theta), r_pts * u_z], dim=-1)

    X_list, Y_list = [], []
    for _ in range(M):
        pts = base_pts[t.randperm(d_max, generator=g)]
        jx = t.randn(d_out, 3, generator=g, dtype=t.float64) * 0.08
        jy = t.randn(d_in, 3, generator=g, dtype=t.float64) * 0.08
        X_list.append(pts[:d_out] + jx)
        Y_list.append(pts[:d_in] + jy)

    X = t.stack(X_list, dim=0).to(device=device, dtype=dtype).contiguous()
    Y = t.stack(Y_list, dim=0).to(device=device, dtype=dtype).contiguous()
    s = (
        (t.randint(0, 2, (M, d_in), generator=g, dtype=t.float64) * 2.0 - 1.0)
        * (0.85 + 0.30 * t.rand(M, d_in, generator=g, dtype=t.float64))
    ).to(device=device, dtype=dtype).contiguous()

    r0_v = _inv_softplus(r0_init - MORSE_R0_MIN)
    sb_v = _inv_softplus(sig_b_init - MORSE_SIGB_MIN)
    gp_v = _inv_softplus(gam_p_init - MORSE_GAMP_MIN)
    raw_r0 = t.linspace(r0_v - 0.08, r0_v + 0.08, M, dtype=t.float64).to(device=device, dtype=dtype).contiguous()
    raw_sig_b = t.linspace(sb_v - 0.08, sb_v + 0.08, M, dtype=t.float64).to(device=device, dtype=dtype).contiguous()
    raw_gam_p = t.linspace(gp_v - 0.08, gp_v + 0.08, M, dtype=t.float64).to(device=device, dtype=dtype).contiguous()

    if include_q:
        q = (
            (t.randint(0, 2, (M, d_out), generator=g, dtype=t.float64) * 2.0 - 1.0)
            * (0.85 + 0.30 * t.rand(M, d_out, generator=g, dtype=t.float64))
        ).to(device=device, dtype=dtype).contiguous()
        g_homeo = t.full((d_out,), float(target_std), device=device, dtype=dtype).contiguous()
        return {
            "X": X,
            "Y": Y,
            "q": q,
            "s": s,
            "raw_r0": raw_r0,
            "raw_sig_b": raw_sig_b,
            "raw_gam_p": raw_gam_p,
            "g_homeo": g_homeo,
        }

    # Gauge-fixed M=1 or M>=2 without redundant row scale on sheet 0:
    signs_row = (t.randint(0, 2, (d_out,), generator=g, dtype=t.float64) * 2.0 - 1.0).to(device=device, dtype=dtype)
    g_homeo = (signs_row * float(target_std)).contiguous()
    out = {
        "X": X,
        "Y": Y,
        "s": s,
        "raw_r0": raw_r0,
        "raw_sig_b": raw_sig_b,
        "raw_gam_p": raw_gam_p,
        "g_homeo": g_homeo,
    }
    if M > 1:
        q_free = (
            (t.randint(0, 2, (M - 1, d_out), generator=g, dtype=t.float64) * 2.0 - 1.0)
            * (0.85 + 0.30 * t.rand(M - 1, d_out, generator=g, dtype=t.float64))
        ).to(device=device, dtype=dtype).contiguous()
        out["q_free"] = q_free
    return out


def _resolve_q_full(params: dict[str, t.Tensor]) -> t.Tensor:
    if "q" in params:
        return params["q"]
    X = params["X"]
    M, d_out, _ = X.shape
    ones0 = t.ones((1, d_out), device=X.device, dtype=X.dtype)
    if "q_free" in params:
        return t.cat([ones0, params["q_free"]], dim=0)
    return ones0


def materialize_chem_morse_pauli_homeo_W(
    params: dict[str, t.Tensor], return_aux: bool = False
) -> t.Tensor | tuple[t.Tensor, dict[str, t.Tensor]]:
    """
    Materializes `W_{ij} = g_{homeo, i} * W_tilde_{ij} / sqrt((1/d_in) sum_{j'} W_tilde_{ij'}^2 + eps_h)`
    where `W_tilde_{ij} = sum_{m=1}^M q_{m,i} s_{m,j} [exp(-(r - r0)^2 / 2 sig_b^2) - gam_p exp(-r^2 / 2 sig_p^2)]`.
    """
    X, Y, s = params["X"], params["Y"], params["s"]
    q = _resolve_q_full(params)
    r0 = F.softplus(params["raw_r0"]) + MORSE_R0_MIN               # (M,)
    sig_b = F.softplus(params["raw_sig_b"]) + MORSE_SIGB_MIN       # (M,)
    gam_p = F.softplus(params["raw_gam_p"]) + MORSE_GAMP_MIN       # (M,)
    g_homeo = params["g_homeo"]                                    # (d_out,)

    diff = X.unsqueeze(2) - Y.unsqueeze(1)                         # (M, d_out, d_in, 3)
    r_sq = (diff * diff).sum(dim=-1) + MORSE_DIST_EPS_SQ           # (M, d_out, d_in)
    r = t.sqrt(r_sq)
    dr = r - r0.view(-1, 1, 1)
    inv_sigb2 = 1.0 / (sig_b * sig_b).view(-1, 1, 1)
    inv_sigp2 = 1.0 / (MORSE_SIGP_FIXED * MORSE_SIGP_FIXED)

    E_b = t.exp(-0.5 * (dr * dr) * inv_sigb2)
    E_p = t.exp(-0.5 * r_sq * inv_sigp2)
    Phi = E_b - gam_p.view(-1, 1, 1) * E_p                         # (M, d_out, d_in)

    W_tilde = ((q.unsqueeze(2) * s.unsqueeze(1)) * Phi).sum(dim=0) # (d_out, d_in)
    rho = t.rsqrt(W_tilde.pow(2).mean(dim=-1, keepdim=True) + HOMEO_EPS)  # (d_out, 1)
    W_hat = W_tilde * rho                                          # (d_out, d_in)
    W = g_homeo.unsqueeze(-1) * W_hat                              # (d_out, d_in)

    if not return_aux:
        return W
    return W, {
        "q_full": q,
        "r0": r0,
        "sig_b": sig_b,
        "gam_p": gam_p,
        "diff": diff,
        "r": r,
        "dr": dr,
        "inv_sigb2": inv_sigb2,
        "E_b": E_b,
        "E_p": E_p,
        "Phi": Phi,
        "W_tilde": W_tilde,
        "rho": rho,
        "W_hat": W_hat,
    }


def grad_chem_morse_pauli_homeo_from_dW(
    dW: t.Tensor, params: dict[str, t.Tensor], aux: dict[str, t.Tensor] | None = None
) -> dict[str, t.Tensor]:
    """
    Exact `0%`-Autograd closed-form gradient of Chemical Morse-Pauli + Turrigiano Row-RMS Homeostasis
    given upstream `dW = dL / dW` (`exact` for arbitrary `HOMEO_EPS > 0`!).
    """
    if aux is None:
        _, aux = materialize_chem_morse_pauli_homeo_W(params, return_aux=True)

    s = params["s"]
    g_homeo = params["g_homeo"]
    q = aux["q_full"]
    W_hat = aux["W_hat"]
    rho = aux["rho"]
    Phi = aux["Phi"]
    E_b, E_p = aux["E_b"], aux["E_p"]
    diff, r, dr = aux["diff"], aux["r"], aux["dr"]
    sig_b, gam_p, inv_sigb2 = aux["sig_b"], aux["gam_p"], aux["inv_sigb2"]
    inv_sigp2 = 1.0 / (MORSE_SIGP_FIXED * MORSE_SIGP_FIXED)

    # 1) Postsynaptic Turrigiano Row-RMS Homeostasis Jacobian:
    g_ghomeo = (dW * W_hat).sum(dim=-1)                            # (d_out,)
    dW_hat = g_homeo.unsqueeze(-1) * dW                            # (d_out, d_in)
    proj_row = (dW_hat * W_hat).mean(dim=-1, keepdim=True)         # (d_out, 1)
    dW_tilde = rho * (dW_hat - W_hat * proj_row)                   # (d_out, d_in) — EXACT for any eps_h > 0!

    # 2) Chemical Morse-Pauli Orbital sheet derivatives:
    dWt_m = dW_tilde.unsqueeze(0)                                  # (1, d_out, d_in)
    qs = q.unsqueeze(2) * s.unsqueeze(1)                           # (M, d_out, d_in)
    gs = (dWt_m * q.unsqueeze(2) * Phi).sum(dim=1)                 # (M, d_in)
    gq_full = (dWt_m * s.unsqueeze(1) * Phi).sum(dim=2)            # (M, d_out)

    # dPhi / dr = -E_b * (r - r0) / sig_b^2 + gam_p * E_p * r / sig_p^2
    # (1 / r) * (dPhi / dr) = -E_b * (r - r0) / (r * sig_b^2) + gam_p * E_p / sig_p^2
    dPhi_dr_over_r = -E_b * (dr / r) * inv_sigb2 + gam_p.view(-1, 1, 1) * E_p * inv_sigp2
    C_rad = dWt_m * qs * dPhi_dr_over_r                            # (M, d_out, d_in)

    # Fast 3D force contraction via bmm (`0` giant 4D reduce overhead when d is large, exact in FP64):
    X, Y = params["X"], params["Y"]
    gX = C_rad.sum(dim=2, keepdim=True) * X - t.bmm(C_rad, Y)      # (M, d_out, 3)
    gY = C_rad.sum(dim=1).unsqueeze(-1) * Y - t.bmm(C_rad.transpose(1, 2), X)  # (M, d_in, 3)

    dwt_qs = dWt_m * qs
    g_r0 = (dwt_qs * E_b * dr * inv_sigb2).sum(dim=(1, 2)) * t.sigmoid(params["raw_r0"])
    inv_sigb3 = inv_sigb2 / sig_b.view(-1, 1, 1)
    g_sigb = (dwt_qs * E_b * (dr * dr) * inv_sigb3).sum(dim=(1, 2)) * t.sigmoid(params["raw_sig_b"])
    g_gamp = -(dwt_qs * E_p).sum(dim=(1, 2)) * t.sigmoid(params["raw_gam_p"])

    grads = {
        "X": gX,
        "Y": gY,
        "s": gs,
        "raw_r0": g_r0,
        "raw_sig_b": g_sigb,
        "raw_gam_p": g_gamp,
        "g_homeo": g_ghomeo,
    }
    if "q" in params:
        grads["q"] = gq_full
    elif "q_free" in params:
        grads["q_free"] = gq_full[1:]
    return grads


def init_chem_3d_manifold_rtrl_trace(
    B: int, Hs: int, m_L: int, dk: int, M: int, d_in: int, cdtype: t.dtype, device: t.device
) -> dict[str, t.Tensor]:
    """
    Direct 3D-Chemical-Manifold Forward RTRL traces (`0` `d_out x d_in` matrix traces!):
    Tracks `d(U_L S_t) / d(X, Y, q, s, raw_r0, raw_sig_b, raw_gam_p, g_homeo)` directly in `O(M(d_out + d_in))`!
    """
    return {
        "EX": t.zeros(B, Hs, m_L, M, dk, 3, dk, dtype=cdtype, device=device),
        "Eq": t.zeros(B, Hs, m_L, M, dk, dk, dtype=cdtype, device=device),
        "EY": t.zeros(B, Hs, m_L, M, d_in, 3, dk, dtype=cdtype, device=device),
        "Es": t.zeros(B, Hs, m_L, M, d_in, dk, dtype=cdtype, device=device),
        "Er0": t.zeros(B, Hs, m_L, M, dk, dtype=cdtype, device=device),
        "Esigb": t.zeros(B, Hs, m_L, M, dk, dtype=cdtype, device=device),
        "Egamp": t.zeros(B, Hs, m_L, M, dk, dtype=cdtype, device=device),
        "Eghomeo": t.zeros(B, Hs, m_L, dk, dk, dtype=cdtype, device=device),
    }


def readout_and_advance_chem_3d_manifold_rtrl_trace(
    G_L: t.Tensor,                 # (B, Hs, m_L, dk_j)
    A_suf: t.Tensor,               # (B, Hs, dk_j, dk_j2)
    Omega_seq: t.Tensor,           # (B, Hs, L, m_L, dk_a, dk_j)
    x_seq: t.Tensor,               # (B, L, d_in) real
    p_chem: dict[str, t.Tensor],
    tr: dict[str, t.Tensor],
) -> dict[str, t.Tensor]:
    """
    100% Analytical `0%`-Autograd Direct 3D-Chemical-Manifold Cross-Window Readout & Forward RTRL Advance,
    incorporating the exact Turrigiano Row-RMS Homeostatic Jacobian chain rule:
      `dz_{b,t,o} / d(xi) = g_{homeo,o} * rho_o * sum_i (x_{b,t,i} - (z_hat_{b,t,o} / d_in) * W_hat_{o,i}) dW_tilde_{o,i}/d(xi)`!
    """
    is_cplx = G_L.is_complex()
    B, Hs, L, m_L, dk, _ = Omega_seq.shape
    M, d_out, _ = p_chem["X"].shape
    d_in = p_chem["Y"].shape[1]
    assert d_out == Hs * dk
    GL_c = G_L.conj() if is_cplx else G_L

    def _ro(fmt: str, E: t.Tensor) -> t.Tensor:
        val = t.einsum(fmt, GL_c, E)
        return val.real if is_cplx else val

    gX = _ro("bhmj,bhmpacj->phac", tr["EX"]).reshape(M, d_out, 3)
    gq = _ro("bhmj,bhmpaj->pha", tr["Eq"]).reshape(M, d_out)
    gY = _ro("bhmj,bhmpicj->pic", tr["EY"])
    gs = _ro("bhmj,bhmpij->pi", tr["Es"])
    gr0 = _ro("bhmj,bhmpj->p", tr["Er0"])
    gsigb = _ro("bhmj,bhmpj->p", tr["Esigb"])
    ggamp = _ro("bhmj,bhmpj->p", tr["Egamp"])
    gghomeo = _ro("bhmj,bhmaj->ha", tr["Eghomeo"]).reshape(d_out)

    _, aux = materialize_chem_morse_pauli_homeo_W(p_chem, return_aux=True)
    W_hat = aux["W_hat"]                                              # (d_out, d_in)
    rho = aux["rho"].squeeze(-1)                                      # (d_out,)
    g_homeo = p_chem["g_homeo"]                                       # (d_out,)
    q = aux["q_full"]
    s = p_chem["s"]
    Phi, E_b, E_p = aux["Phi"], aux["E_b"], aux["E_p"]
    diff, r, dr = aux["diff"], aux["r"], aux["dr"]
    sig_b, gam_p, inv_sigb2 = aux["sig_b"], aux["gam_p"], aux["inv_sigb2"]
    inv_sigp2 = 1.0 / (MORSE_SIGP_FIXED * MORSE_SIGP_FIXED)

    # 1) `g_homeo` local derivative: dz_{b,t,(h,a)} / dg_{homeo,(h,a)} = z_hat_{b,t,(h,a)}
    z_hat = (x_seq @ W_hat.T).view(B, L, Hs, dk).permute(0, 2, 1, 3)  # (B, Hs, L, dk_a) real
    dEghomeo = t.einsum("bhlmaj,bhla->bhmaj", Omega_seq, z_hat.to(Omega_seq.dtype))

    # 2) Homeostatically scaled & centered input contraction `C_eff[b, h, m_L, dk_j, dk_a, d_in]`:
    #    C_eff[..., a, i] = (g_homeo * rho)_{(h,a)} * sum_t Omega[b,h,t,m,a,j] * (x[b,t,i] - (z_hat[b,h,t,a]/d_in) * W_hat[(h,a), i])
    scale_ha = (g_homeo * rho).view(1, Hs, 1, 1, dk, 1).to(Omega_seq.dtype)
    Om_scaled = Omega_seq * scale_ha                                  # (B, Hs, L, m_L, dk_a, dk_j)
    x_c = x_seq.to(Omega_seq.dtype)
    What_h = W_hat.view(Hs, dk, d_in).to(Omega_seq.dtype)             # (Hs, dk_a, d_in)
    zhat_over_d = (z_hat / float(d_in)).to(Omega_seq.dtype)           # (B, Hs, L, dk_a)

    C_raw = t.einsum("bhlmaj,bli->bhmjai", Om_scaled, x_c)            # (B, Hs, m_L, dk_j, dk_a, d_in)
    Om_zhat = t.einsum("bhlmaj,bhla->bhmja", Om_scaled, zhat_over_d)  # (B, Hs, m_L, dk_j, dk_a)
    C_eff = C_raw - Om_zhat.unsqueeze(-1) * What_h.view(1, Hs, 1, 1, dk, d_in)

    # 3) Push `C_eff` into all 7 chemical orbital parameters (`q, s, X, Y, raw_r0, raw_sig_b, raw_gam_p`):
    cdtype = Omega_seq.dtype
    sPhi_h = (s.unsqueeze(1) * Phi).view(M, Hs, dk, d_in).to(cdtype)
    qPhi_h = (q.unsqueeze(2) * Phi).view(M, Hs, dk, d_in).to(cdtype)
    dEq = t.einsum("bhmjai,phai->bhmpaj", C_eff, sPhi_h)
    dEs = t.einsum("bhmjai,phai->bhmpij", C_eff, qPhi_h)

    qs = q.unsqueeze(2) * s.unsqueeze(1)                              # (M, d_out, d_in)
    dPhi_dr_over_r = -E_b * (dr / r) * inv_sigb2 + gam_p.view(-1, 1, 1) * E_p * inv_sigp2
    F_chem_h = ((qs * dPhi_dr_over_r).unsqueeze(-1) * diff).view(M, Hs, dk, d_in, 3).to(cdtype)
    dEX = t.einsum("bhmjai,phaic->bhmpacj", C_eff, F_chem_h)
    dEY = -t.einsum("bhmjai,phaic->bhmpicj", C_eff, F_chem_h)

    K_r0_h = (qs * E_b * dr * inv_sigb2 * t.sigmoid(p_chem["raw_r0"]).view(-1, 1, 1)).view(M, Hs, dk, d_in).to(cdtype)
    inv_sigb3 = inv_sigb2 / sig_b.view(-1, 1, 1)
    K_sb_h = (qs * E_b * (dr * dr) * inv_sigb3 * t.sigmoid(p_chem["raw_sig_b"]).view(-1, 1, 1)).view(M, Hs, dk, d_in).to(cdtype)
    K_gp_h = (-(qs * E_p) * t.sigmoid(p_chem["raw_gam_p"]).view(-1, 1, 1)).view(M, Hs, dk, d_in).to(cdtype)

    dEr0 = t.einsum("bhmjai,phai->bhmpj", C_eff, K_r0_h)
    dEsigb = t.einsum("bhmjai,phai->bhmpj", C_eff, K_sb_h)
    dEgamp = t.einsum("bhmjai,phai->bhmpj", C_eff, K_gp_h)

    def _prop(E_prev: t.Tensor, dE: t.Tensor) -> t.Tensor:
        shp = E_prev.shape
        lead = math.prod(shp[2:-1])
        return t.matmul(E_prev.reshape(B, Hs, lead, dk), A_suf).view(shp) + dE

    tr["EX"] = _prop(tr["EX"], dEX)
    tr["Eq"] = _prop(tr["Eq"], dEq)
    tr["EY"] = _prop(tr["EY"], dEY)
    tr["Es"] = _prop(tr["Es"], dEs)
    tr["Er0"] = _prop(tr["Er0"], dEr0)
    tr["Esigb"] = _prop(tr["Esigb"], dEsigb)
    tr["Egamp"] = _prop(tr["Egamp"], dEgamp)
    tr["Eghomeo"] = _prop(tr["Eghomeo"], dEghomeo)

    return {
        "X": gX,
        "Y": gY,
        "q": gq,
        "s": gs,
        "raw_r0": gr0,
        "raw_sig_b": gsigb,
        "raw_gam_p": ggamp,
        "g_homeo": gghomeo,
    }


# ======================================================================================
# 2. Theorem R30-1B: Real PDB 3D Folded Kirchhoff Mesh + `0, 1, 4` H-Bond Ridge + MWC Allostery
# ======================================================================================
ALLO_CA_DEFAULT = 0.85  # MWC conformational coupling amplitude c_a (alpha in (0.15, 1.85), strictly > 0!)


def hbond_ridge014_fwd(
    x: t.Tensor, g0: t.Tensor, g1: t.Tensor, g4: t.Tensor, d_out: int, d_in: int
) -> t.Tensor:
    """
    Matrix-free Secondary-Structure Hydrogen-Bond Pitch Ridge `y = Ridge_{0,1,4}(g0, g1, g4) x`:
      - `0`: self-channel catalytic site
      - `+1`: peptide covalent backbone bond `(i - 1)`
      - `+4`: Pauling-Corey alpha-helix `i -> i + 4` backbone `C=O...H-N` hydrogen-bond pitch!
    Generalized cleanly to both square (`d_out == d_in`) and rectangular (`d_out != d_in`) projections.
    """
    if d_out == d_in:
        return g0 * x + g1 * t.roll(x, shifts=1, dims=-1) + g4 * t.roll(x, shifts=4, dims=-1)
    if d_out > d_in:
        idx = t.arange(d_out, device=x.device)
        j0 = idx % d_in
        j1 = (idx - 1) % d_in
        j4 = (idx - 4) % d_in
        return g0 * x[..., j0] + g1 * x[..., j1] + g4 * x[..., j4]
    # d_out < d_in:
    idx = t.arange(d_in, device=x.device)
    i0 = idx % d_out
    i1 = (idx + 1) % d_out
    i4 = (idx + 4) % d_out
    y = t.zeros(*x.shape[:-1], d_out, device=x.device, dtype=x.dtype)
    y.index_add_(-1, i0, x * g0)
    y.index_add_(-1, i1, x * g1)
    y.index_add_(-1, i4, x * g4)
    return y


def hbond_ridge014_bwd(
    dy: t.Tensor,
    x: t.Tensor,
    g0: t.Tensor,
    g1: t.Tensor,
    g4: t.Tensor,
    d_out: int,
    d_in: int,
    need_dx: bool = True,
) -> tuple[t.Tensor | None, t.Tensor, t.Tensor, t.Tensor]:
    """Matrix-free adjoint `(dx, gg0, gg1, gg4)` of `hbond_ridge014_fwd` (`0` `d_out x d_in` matrix!)."""
    dy2 = dy.reshape(-1, d_out)
    x2 = x.reshape(-1, d_in)
    if d_out == d_in:
        gg0 = (dy2 * x2).sum(dim=0)
        gg1 = (dy2 * t.roll(x2, shifts=1, dims=-1)).sum(dim=0)
        gg4 = (dy2 * t.roll(x2, shifts=4, dims=-1)).sum(dim=0)
        dx = (
            g0 * dy
            + t.roll(g1 * dy, shifts=-1, dims=-1)
            + t.roll(g4 * dy, shifts=-4, dims=-1)
        ) if need_dx else None
        return dx, gg0, gg1, gg4

    if d_out > d_in:
        idx = t.arange(d_out, device=x.device)
        j0 = idx % d_in
        j1 = (idx - 1) % d_in
        j4 = (idx - 4) % d_in
        gg0 = (dy2 * x2[:, j0]).sum(dim=0)
        gg1 = (dy2 * x2[:, j1]).sum(dim=0)
        gg4 = (dy2 * x2[:, j4]).sum(dim=0)
        dx = None
        if need_dx:
            dx = t.zeros_like(x)
            dx.index_add_(-1, j0, dy * g0)
            dx.index_add_(-1, j1, dy * g1)
            dx.index_add_(-1, j4, dy * g4)
        return dx, gg0, gg1, gg4

    # d_out < d_in:
    idx = t.arange(d_in, device=x.device)
    i0 = idx % d_out
    i1 = (idx + 1) % d_out
    i4 = (idx + 4) % d_out
    gg0 = (dy2[:, i0] * x2).sum(dim=0)
    gg1 = (dy2[:, i1] * x2).sum(dim=0)
    gg4 = (dy2[:, i4] * x2).sum(dim=0)
    dx = (g0 * dy[..., i0] + g1 * dy[..., i1] + g4 * dy[..., i4]) if need_dx else None
    return dx, gg0, gg1, gg4


def init_chembio_pdb_allosteric_params(
    d_out: int,
    d_in: int,
    k_L: int,
    k_R: int,
    r_a: int,
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float64,
    target_std: float | None = None,
    include_allostery: bool = True,
) -> dict[str, t.Tensor]:
    """
    Initializes `(P, g0, g1, g4)` + optional MWC Allosteric Sensor/Effector Pockets `(U_in, V_in, U_out, V_out)`
    with variance matched to `target_std^2` (`1 / d_in`):
      - 52% variance in 3D PDB Kirchhoff Green's anchor pins `P in R^{k_L x k_R}`
      - 48% variance split across secondary-structure H-bond ridge `(g0, g1, g4)` (`0`, `+1` peptide, `+4` alpha-helix)
      - Non-zero symmetry-broken MWC pockets (`V_* ~ N(0, 1/d_in)`, `U_* ~ N(0, 0.12^2 / r_a)`) so `alpha_in, alpha_out`
        start smoothly around `1.0 +- 0.10` in the high-gain linear regime of `tanh` with non-zero gradients at step 0!
    """
    g = t.Generator(device="cpu").manual_seed(seed)
    if target_std is None:
        target_std = 1.0 / math.sqrt(float(d_in))

    d_max = max(d_out, d_in)
    frob_tot_sq = float(d_out * d_in) * (target_std ** 2)
    sigma_P = math.sqrt(0.52 * frob_tot_sq / float(max(1, k_L * k_R)))
    sigma_g = math.sqrt(0.48 * frob_tot_sq / float(3 * d_max))

    P = (t.randn(k_L, k_R, generator=g, dtype=t.float64) * sigma_P).to(device=device, dtype=dtype).contiguous()
    s0 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
    s1 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
    s4 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
    g0 = (s0 * sigma_g * (0.90 + 0.25 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype).contiguous()
    g1 = (s1 * sigma_g * (0.80 + 0.25 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype).contiguous()
    g4 = (s4 * sigma_g * (0.80 + 0.25 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype).contiguous()

    out = {"P": P, "g0": g0, "g1": g1, "g4": g4}
    if include_allostery:
        assert r_a >= 1
        sig_v = 1.0 / math.sqrt(float(d_in))
        sig_u = 0.12 / math.sqrt(float(r_a))
        out["V_in"] = (t.randn(d_in, r_a, generator=g, dtype=t.float64) * sig_v).to(device=device, dtype=dtype).contiguous()
        out["U_in"] = (t.randn(d_in, r_a, generator=g, dtype=t.float64) * sig_u).to(device=device, dtype=dtype).contiguous()
        out["V_out"] = (t.randn(d_in, r_a, generator=g, dtype=t.float64) * sig_v).to(device=device, dtype=dtype).contiguous()
        out["U_out"] = (t.randn(d_out, r_a, generator=g, dtype=t.float64) * sig_u).to(device=device, dtype=dtype).contiguous()
    return out


def chembio_pdb_allosteric_fwd(
    x: t.Tensor,
    G_L: t.Tensor,
    G_R: t.Tensor,
    params: dict[str, t.Tensor],
    c_a: float = ALLO_CA_DEFAULT,
) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """
    Matrix-free forward for `Theorem R30-1B` (`NEVER` materializes `W_fold in R^{d_out x d_in}`!):
      `y_t = alpha_out(x_t) * (W_fold(P, g0, g1, g4) (alpha_in(x_t) * x_t))`
    """
    d_out, d_in = G_L.shape[0], G_R.shape[0]
    has_allo = ("U_in" in params)

    if has_allo:
        h_in = x @ params["V_in"]                          # (..., r_a)
        th_in = t.tanh(h_in @ params["U_in"].T)            # (..., d_in)
        alpha_in = 1.0 + c_a * th_in
        sig_in = c_a * (1.0 - th_in * th_in)
        x_mod = alpha_in * x
    else:
        h_in = th_in = alpha_in = sig_in = None
        x_mod = x

    x_anc = x_mod @ G_R                                    # (..., k_R)
    u_fold = (x_anc @ params["P"].T) @ G_L.T + hbond_ridge014_fwd(
        x_mod, params["g0"], params["g1"], params["g4"], d_out, d_in
    )

    if has_allo:
        h_out = x @ params["V_out"]                        # (..., r_a)
        th_out = t.tanh(h_out @ params["U_out"].T)         # (..., d_out)
        alpha_out = 1.0 + c_a * th_out
        sig_out = c_a * (1.0 - th_out * th_out)
        y = alpha_out * u_fold
    else:
        h_out = th_out = alpha_out = sig_out = None
        y = u_fold

    cache = {
        "has_allo": has_allo,
        "x_mod": x_mod,
        "x_anc": x_anc,
        "u_fold": u_fold,
        "h_in": h_in,
        "alpha_in": alpha_in,
        "sig_in": sig_in,
        "h_out": h_out,
        "alpha_out": alpha_out,
        "sig_out": sig_out,
    }
    return y, cache


def chembio_pdb_allosteric_bwd_intra(
    dy: t.Tensor,
    x: t.Tensor,
    G_L: t.Tensor,
    G_R: t.Tensor,
    params: dict[str, t.Tensor],
    cache: dict[str, t.Tensor],
    need_dx: bool = True,
    need_grads: bool = True,
) -> tuple[t.Tensor | None, dict[str, t.Tensor]]:
    """
    Exact `0%`-Autograd matrix-free adjoint `(dx, intra_grads)` for `chembio_pdb_allosteric_fwd`:
    Propagates sensitivities through `alpha_out`, `W_fold(P, g0, g1, g4)`, AND `alpha_in(x) * x`!
    """
    d_out, k_L = G_L.shape
    d_in, k_R = G_R.shape
    has_allo = bool(cache["has_allo"])
    x2 = x.reshape(-1, d_in)
    grads: dict[str, t.Tensor] = {}

    if has_allo:
        alpha_out = cache["alpha_out"]
        du = dy * alpha_out                                # (..., d_out)
        ds_out = (dy * cache["u_fold"]) * cache["sig_out"] # (..., d_out)
        ds_out2 = ds_out.reshape(-1, d_out)
        r_a = params["U_out"].shape[1]
        h_out2 = cache["h_out"].reshape(-1, r_a)
        dh_out = ds_out @ params["U_out"]                  # (..., r_a)
        if need_grads:
            grads["U_out"] = ds_out2.T @ h_out2
            grads["V_out"] = x2.T @ dh_out.reshape(-1, r_a)
        dx_out_gate = (dh_out @ params["V_out"].T) if need_dx else None
    else:
        du = dy
        dx_out_gate = None

    du_anc = du @ G_L                                      # (..., k_L)
    need_dx_mod = need_dx or (has_allo and need_grads)
    dx_mod_ridge, gg0, gg1, gg4 = hbond_ridge014_bwd(
        du, cache["x_mod"], params["g0"], params["g1"], params["g4"], d_out, d_in, need_dx=need_dx_mod
    )
    if need_grads:
        grads["P"] = du_anc.reshape(-1, k_L).T @ cache["x_anc"].reshape(-1, k_R)
        grads["g0"] = gg0
        grads["g1"] = gg1
        grads["g4"] = gg4

    if not need_dx_mod:
        return None, grads

    dx_mod = ((du_anc @ params["P"]) @ G_R.T) + dx_mod_ridge
    if not has_allo:
        return (dx_mod if need_dx else None), grads

    ds_in = (dx_mod * x) * cache["sig_in"]                 # (..., d_in)
    ds_in2 = ds_in.reshape(-1, d_in)
    r_a = params["U_in"].shape[1]
    h_in2 = cache["h_in"].reshape(-1, r_a)
    dh_in = ds_in @ params["U_in"]                         # (..., r_a)
    if need_grads:
        grads["U_in"] = ds_in2.T @ h_in2
        grads["V_in"] = x2.T @ dh_in.reshape(-1, r_a)

    dx = (dx_mod * cache["alpha_in"] + (dh_in @ params["V_in"].T) + dx_out_gate) if need_dx else None
    return dx, grads


def materialize_pdb_fold_W_for_rank_audit_only(
    G_L: t.Tensor, G_R: t.Tensor, P: t.Tensor, g0: t.Tensor, g1: t.Tensor, g4: t.Tensor
) -> t.Tensor:
    """Materializes static `W_fold` ONLY for `matrix_rank` / `erank` FP64 spectral audit (`never` in RTRL!)."""
    d_out, d_in = G_L.shape[0], G_R.shape[0]
    eye_in = t.eye(d_in, device=G_L.device, dtype=G_L.dtype)
    W_T = ((eye_in @ G_R) @ P.T) @ G_L.T + hbond_ridge014_fwd(eye_in, g0, g1, g4, d_out, d_in)
    return W_T.T.contiguous()


def init_chembio_allosteric_rtrl_trace(
    B: int,
    Hs: int,
    m_L: int,
    dk: int,
    k_L: int,
    k_R: int,
    d_out: int,
    d_in: int,
    r_a: int,
    cdtype: t.dtype,
    device: t.device,
) -> dict[str, t.Tensor]:
    """
    Matrix-Free Anchor + Allosteric-Pocket Forward RTRL trace dictionary (`0` `d_out x d_in` matrices!):
      - `E_P`: `(B, Hs, m_L, k_L, k_R, dk)` in 3D PDB Kirchhoff Green anchor space
      - `E_g0, E_g1, E_g4`: `(B, d_max, m_L, dk)` `1D` peptide + `i+4` alpha-helix H-bond ridge traces
      - `E_Uout`: `(B, Hs, m_L, dk_a, r_a, dk)` (`U_out` is strictly head-local!)
      - `E_Vout, E_Uin, E_Vin`: `(B, Hs, m_L, d_in, r_a, dk)` (`O(d_in * r_a)` pocket traces!)
    """
    d_max = max(d_out, d_in)
    return {
        "E_P": t.zeros(B, Hs, m_L, k_L, k_R, dk, dtype=cdtype, device=device),
        "E_g0": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
        "E_g1": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
        "E_g4": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
        "E_Uout": t.zeros(B, Hs, m_L, dk, r_a, dk, dtype=cdtype, device=device),
        "E_Vout": t.zeros(B, Hs, m_L, d_in, r_a, dk, dtype=cdtype, device=device),
        "E_Uin": t.zeros(B, Hs, m_L, d_in, r_a, dk, dtype=cdtype, device=device),
        "E_Vin": t.zeros(B, Hs, m_L, d_in, r_a, dk, dtype=cdtype, device=device),
    }


def _pullback_head_omega_through_wfold_T(
    Om_mod: t.Tensor,              # (B, Hs, L, m_L, dk_a, dk_j) complex/real (= alpha_out * Omega)
    Om_u: t.Tensor,                # (B, Hs, L, m_L, k_L, dk_j) already contracted with G_L!
    G_R_basis: t.Tensor,           # (d_in, k_R) real
    P: t.Tensor,                   # (k_L, k_R) real
    g0: t.Tensor,                  # (d_max,) real
    g1: t.Tensor,                  # (d_max,) real
    g4: t.Tensor,                  # (d_max,) real
    d_out: int,
    d_in: int,
) -> t.Tensor:
    """
    Computes `Xi[b, h, t, m_L, dk_j, p] = sum_{a=0}^{dk-1} Om_mod[b, h, t, m_L, a, j] * W_fold[(h,a), p]`
    **100% MATRIX-FREE** (never forming `W_fold in R^{d_out x d_in}`!) across square AND rectangular shapes!
    """
    B, Hs, L, m_L, dk, _ = Om_mod.shape
    dt = Om_mod.dtype
    P_c = P.to(dt)
    GR_c = G_R_basis.to(dt)

    # 1) 3D Folded Green's Anchor pullback: `(Om_u @ P) @ G_R^T`
    Xi_v = t.einsum("bhlmuj,uv->bhlmvj", Om_u, P_c)        # (B, Hs, L, m_L, k_R, dk_j)
    Xi = t.einsum("bhlmvj,pv->bhlmjp", Xi_v, GR_c)         # (B, Hs, L, m_L, dk_j, d_in)

    # 2) `0, 1, 4` H-Bond Ridge pullback per head `h` (`o = h * dk + a`):
    Om_ja = Om_mod.permute(0, 1, 2, 3, 5, 4).contiguous()  # (B, Hs, L, m_L, dk_j, dk_a)
    if d_out >= d_in:
        g0_h = g0.view(Hs, dk).to(dt).view(1, Hs, 1, 1, 1, dk)
        g1_h = g1.view(Hs, dk).to(dt).view(1, Hs, 1, 1, 1, dk)
        g4_h = g4.view(Hs, dk).to(dt).view(1, Hs, 1, 1, 1, dk)
        for h_i in range(Hs):
            o_idx = t.arange(h_i * dk, (h_i + 1) * dk, device=Om_mod.device)
            Xi[:, h_i].index_add_(-1, o_idx % d_in, Om_ja[:, h_i] * g0_h[:, h_i])
            Xi[:, h_i].index_add_(-1, (o_idx - 1) % d_in, Om_ja[:, h_i] * g1_h[:, h_i])
            Xi[:, h_i].index_add_(-1, (o_idx - 4) % d_in, Om_ja[:, h_i] * g4_h[:, h_i])
    else:
        # d_out < d_in: entry (o, p) has g0[p] if o == p % d_out, g1[p] if o == (p+1) % d_out, g4[p] if o == (p+4) % d_out
        idx_p = t.arange(d_in, device=Om_mod.device)
        g0_c, g1_c, g4_c = g0.to(dt), g1.to(dt), g4.to(dt)
        for off, g_vec in ((0, g0_c), (1, g1_c), (4, g4_c)):
            o_map = (idx_p + off) % d_out
            h_map = o_map // dk
            a_map = o_map % dk
            for h_i in range(Hs):
                mask_p = (h_map == h_i)
                if mask_p.any():
                    p_sel = idx_p[mask_p]
                    a_sel = a_map[mask_p]
                    Xi[:, h_i, :, :, :, p_sel] = (
                        Xi[:, h_i, :, :, :, p_sel]
                        + Om_ja[:, h_i, :, :, :, a_sel] * g_vec[p_sel].view(1, 1, 1, -1)
                    )
    return Xi


def readout_and_advance_chembio_allosteric_rtrl(
    G_L_state: t.Tensor,           # (B, Hs, m_L, dk_j)
    A_suf: t.Tensor,               # (B, Hs, dk_j, dk_j2)
    Omega_seq: t.Tensor,           # (B, Hs, L, m_L, dk_a, dk_j) sensitivity wrt final output y_{b,t,(h,a)}
    x_seq: t.Tensor,               # (B, L, d_in) raw input x_t
    fwd_cache: dict[str, t.Tensor],
    G_L_basis: t.Tensor,           # (d_out, k_L)
    G_R_basis: t.Tensor,           # (d_in, k_R)
    params: dict[str, t.Tensor],
    tr: dict[str, t.Tensor],
) -> dict[str, t.Tensor]:
    """
    100% Analytical `0%`-Autograd Matrix-Free Cross-Window Readout & Forward RTRL Advance for `Theorem R30-1B`:
    Propagates `(P, g0, g1, g4, U_out, V_out, U_in, V_in)` across window boundaries without ever forming `W_fold`!
    """
    is_cplx = G_L_state.is_complex()
    dt = Omega_seq.dtype
    B, Hs, L, m_L, dk, _ = Omega_seq.shape
    d_out, k_L = G_L_basis.shape
    d_in, k_R = G_R_basis.shape
    r_a = params["U_out"].shape[1]
    GLs_c = G_L_state.conj() if is_cplx else G_L_state

    # --- 1) Cross-window readout at window entry (`G_L_state = U_L @ GS_0`) ---
    def _ro(fmt: str, E: t.Tensor) -> t.Tensor:
        val = t.einsum(fmt, GLs_c, E)
        return val.real if is_cplx else val

    gP = _ro("bhmj,bhmuvj->uv", tr["E_P"])
    gU_out = _ro("bhmj,bhmarj->har", tr["E_Uout"]).reshape(d_out, r_a)
    gV_out = _ro("bhmj,bhmirj->ir", tr["E_Vout"])
    gU_in = _ro("bhmj,bhmprj->pr", tr["E_Uin"])
    gV_in = _ro("bhmj,bhmirj->ir", tr["E_Vin"])

    if d_out >= d_in:
        gg0 = _ro("bhmj,bhamj->ha", tr["E_g0"].view(B, Hs, dk, m_L, dk)).reshape(d_out)
        gg1 = _ro("bhmj,bhamj->ha", tr["E_g1"].view(B, Hs, dk, m_L, dk)).reshape(d_out)
        gg4 = _ro("bhmj,bhamj->ha", tr["E_g4"].view(B, Hs, dk, m_L, dk)).reshape(d_out)
    else:
        idx_j = t.arange(d_in, device=G_L_state.device)
        h0 = (idx_j % d_out) // dk
        h1 = ((idx_j + 1) % d_out) // dk
        h4 = ((idx_j + 4) % d_out) // dk
        if is_cplx:
            gg0 = (GLs_c[:, h0, :, :] * tr["E_g0"]).real.sum(dim=(0, -1, -2))
            gg1 = (GLs_c[:, h1, :, :] * tr["E_g1"]).real.sum(dim=(0, -1, -2))
            gg4 = (GLs_c[:, h4, :, :] * tr["E_g4"]).real.sum(dim=(0, -1, -2))
        else:
            gg0 = (GLs_c[:, h0, :, :] * tr["E_g0"]).sum(dim=(0, -1, -2))
            gg1 = (GLs_c[:, h1, :, :] * tr["E_g1"]).sum(dim=(0, -1, -2))
            gg4 = (GLs_c[:, h4, :, :] * tr["E_g4"]).sum(dim=(0, -1, -2))

    # --- 2) Modulated sensitivity `Om_mod = alpha_out * Omega_seq` wrt `u_fold = W_fold @ x_mod` ---
    alpha_out_h = fwd_cache["alpha_out"].view(B, L, Hs, dk).permute(0, 2, 1, 3).to(dt)  # (B, Hs, L, dk_a)
    Om_mod = Omega_seq * alpha_out_h.unsqueeze(3).unsqueeze(-1)                         # (B, Hs, L, m_L, dk_a, dk_j)

    GL_h = G_L_basis.view(Hs, dk, k_L).to(dt)
    x_anc_c = fwd_cache["x_anc"].to(dt)                                                 # (B, L, k_R)
    Om_u = t.einsum("bhlmaj,hau->bhlmuj", Om_mod, GL_h)                                 # (B, Hs, L, m_L, k_L, dk_j)
    dE_P = t.einsum("bhlmuj,blv->bhmuvj", Om_u, x_anc_c)                                # (B, Hs, m_L, k_L, k_R, dk_j)

    # --- 3) `0, 1, 4` H-Bond Pitch Ridge trace injection on `x_mod = alpha_in * x` ---
    x_mod_c = fwd_cache["x_mod"].to(dt)                                                 # (B, L, d_in)
    if d_out >= d_in:
        idx_i = t.arange(d_out, device=G_L_state.device)
        x0 = x_mod_c[:, :, idx_i % d_in].view(B, L, Hs, dk)
        x1 = x_mod_c[:, :, (idx_i - 1) % d_in].view(B, L, Hs, dk)
        x4 = x_mod_c[:, :, (idx_i - 4) % d_in].view(B, L, Hs, dk)
        dEg0 = t.einsum("blha,bhlmaj->bhamj", x0, Om_mod).reshape(B, d_out, m_L, dk)
        dEg1 = t.einsum("blha,bhlmaj->bhamj", x1, Om_mod).reshape(B, d_out, m_L, dk)
        dEg4 = t.einsum("blha,bhlmaj->bhamj", x4, Om_mod).reshape(B, d_out, m_L, dk)
        tr["E_g0"] = t.matmul(tr["E_g0"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg0
        tr["E_g1"] = t.matmul(tr["E_g1"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg1
        tr["E_g4"] = t.matmul(tr["E_g4"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg4
    else:
        idx_j = t.arange(d_in, device=G_L_state.device)
        i0 = idx_j % d_out
        i1 = (idx_j + 1) % d_out
        i4 = (idx_j + 4) % d_out
        h0, h1, h4 = i0 // dk, i1 // dk, i4 // dk
        Om_flat = Om_mod.permute(0, 2, 1, 4, 3, 5).reshape(B, L, d_out, m_L, dk)
        dEg0 = t.einsum("blp,blpmj->bpmj", x_mod_c, Om_flat[:, :, i0, :, :])
        dEg1 = t.einsum("blp,blpmj->bpmj", x_mod_c, Om_flat[:, :, i1, :, :])
        dEg4 = t.einsum("blp,blpmj->bpmj", x_mod_c, Om_flat[:, :, i4, :, :])
        tr["E_g0"] = t.einsum("bpmq,bpqj->bpmj", tr["E_g0"], A_suf[:, h0, :, :]) + dEg0
        tr["E_g1"] = t.einsum("bpmq,bpqj->bpmj", tr["E_g1"], A_suf[:, h1, :, :]) + dEg1
        tr["E_g4"] = t.einsum("bpmq,bpqj->bpmj", tr["E_g4"], A_suf[:, h4, :, :]) + dEg4

    # --- 4) Output Allosteric Pocket `(U_out, V_out)` trace injection ---
    # dy / ds_out = u_fold * sig_out
    gam_out_h = (fwd_cache["u_fold"] * fwd_cache["sig_out"]).view(B, L, Hs, dk).permute(0, 2, 1, 3).to(dt)
    Om_sout = Omega_seq * gam_out_h.unsqueeze(3).unsqueeze(-1)                          # (B, Hs, L, m_L, dk_a, dk_j)
    h_out_c = fwd_cache["h_out"].to(dt)                                                 # (B, L, r_a)
    x_raw_c = x_seq.to(dt)                                                              # (B, L, d_in)
    Uout_h = params["U_out"].view(Hs, dk, r_a).to(dt)                                   # (Hs, dk_a, r_a)

    dE_Uout = t.einsum("bhlmaj,blr->bhmarj", Om_sout, h_out_c)
    Psi_Vout = t.einsum("bhlmaj,har->bhlmrj", Om_sout, Uout_h)                          # (B, Hs, L, m_L, r_a, dk_j)
    dE_Vout = t.einsum("bli,bhlmrj->bhmirj", x_raw_c, Psi_Vout)

    # --- 5) Input Allosteric Pocket `(U_in, V_in)` exact matrix-free chain-rule pullback ---
    Xi = _pullback_head_omega_through_wfold_T(
        Om_mod, Om_u, G_R_basis, params["P"], params["g0"], params["g1"], params["g4"], d_out, d_in
    )                                                                                   # (B, Hs, L, m_L, dk_j, d_in)
    x_sig_in = (x_seq * fwd_cache["sig_in"]).to(dt)                                     # (B, L, d_in)
    Delta_sin = Xi * x_sig_in.view(B, 1, L, 1, 1, d_in)                                 # (B, Hs, L, m_L, dk_j, d_in)
    h_in_c = fwd_cache["h_in"].to(dt)                                                   # (B, L, r_a)
    U_in_c = params["U_in"].to(dt)                                                      # (d_in, r_a)

    dE_Uin = t.einsum("bhlmjp,blr->bhmprj", Delta_sin, h_in_c)
    Delta_hin = t.einsum("bhlmjp,pr->bhlmjr", Delta_sin, U_in_c)                        # (B, Hs, L, m_L, dk_j, r_a)
    dE_Vin = t.einsum("bli,bhlmjr->bhmirj", x_raw_c, Delta_hin)

    def _prop_h(E_prev: t.Tensor, dE: t.Tensor) -> t.Tensor:
        shp = E_prev.shape
        lead = math.prod(shp[2:-1])
        return t.matmul(E_prev.reshape(B, Hs, lead, dk), A_suf).view(shp) + dE

    tr["E_P"] = _prop_h(tr["E_P"], dE_P)
    tr["E_Uout"] = _prop_h(tr["E_Uout"], dE_Uout)
    tr["E_Vout"] = _prop_h(tr["E_Vout"], dE_Vout)
    tr["E_Uin"] = _prop_h(tr["E_Uin"], dE_Uin)
    tr["E_Vin"] = _prop_h(tr["E_Vin"], dE_Vin)

    return {
        "P": gP,
        "g0": gg0,
        "g1": gg1,
        "g4": gg4,
        "U_out": gU_out,
        "V_out": gV_out,
        "U_in": gU_in,
        "V_in": gV_in,
    }


# ======================================================================================
# 3. Strict Equal-Parameter (`~8.0x`, `<= 512` at `64x64`) Rank & `erank` Audit in FP64
# ======================================================================================
def verify_equal_param_chembio_rank_audit_fp64(device: t.device) -> dict:
    t.set_grad_enabled(False)
    d = 64
    dense_p = d * d  # 4,096
    g = t.Generator(device="cpu").manual_seed(3011)

    W_dense = (t.randn(d, d, generator=g, dtype=t.float64) / math.sqrt(d)).to(device)
    W_lora = (
        t.randn(d, 4, generator=g, dtype=t.float64)
        @ t.randn(4, d, generator=g, dtype=t.float64)
        / math.sqrt(4.0 * d)
    ).to(device)

    # Physics R29-1A (513p) & Physics R29-1B Flat 1D GreenRidge (508p):
    p_r29_1a = V29.init_3d_screened_gravity_params(d, d, M=1, seed=3012, device=device, dtype=t.float64)
    W_r29_1a = V29.materialize_3d_screened_gravity_W(**p_r29_1a)

    G1d_19, _ = V29.build_discrete_green_propagator(d, 19, device=device, dtype=t.float64)
    G1d_20, _ = V29.build_discrete_green_propagator(d, 20, device=device, dtype=t.float64)
    p_r29_1b = V29.init_elastic_green_ridge_params(d, d, 19, 20, seed=3013, device=device, dtype=t.float64, include_ridge=True)
    W_r29_1b = V29.materialize_elastic_green_ridge_W_for_rank_audit_only(
        G1d_19, G1d_20, p_r29_1b["P"], p_r29_1b["g1"], p_r29_1b["g2"], include_ridge=True
    )

    # Chemistry R30-1A: Morse-Pauli + Turrigiano Row-RMS Homeostasis (M=1, gauge-fixed -> 515p, 3x515 = 1,545 QKV):
    p_r30_1a = init_chem_morse_pauli_homeo_params(d, d, M=1, seed=3014, device=device, dtype=t.float64, include_q=False)
    n_p_r30_1a = sum(v.numel() for v in p_r30_1a.values())
    assert n_p_r30_1a == 515, f"Expected 515 params for 64x64 Chem R30-1A (3x515=1545), got {n_p_r30_1a}"
    W_r30_1a = materialize_chem_morse_pauli_homeo_W(p_r30_1a)

    # BioTopo Static R30-6a: Real 1UBQ 3D Fold (16 x 20 = 320) + H-Bond Ridge_{0,1,4} (3*64 = 192) = 512p (8.000x):
    G_ubq_16, _ = build_pdb_kirchhoff_green_propagator(d, 16, "1UBQ", device=device, dtype=t.float64)
    G_ubq_20, _ = build_pdb_kirchhoff_green_propagator(d, 20, "1UBQ", device=device, dtype=t.float64)
    p_r30_6a = init_chembio_pdb_allosteric_params(d, d, 16, 20, r_a=1, seed=3015, device=device, dtype=t.float64, include_allostery=False)
    n_p_6a = sum(v.numel() for v in p_r30_6a.values())
    assert n_p_6a == 512, f"Expected 512 params for 6a static PDB fold, got {n_p_6a}"
    W_r30_6a = materialize_pdb_fold_W_for_rank_audit_only(
        G_ubq_16, G_ubq_20, p_r30_6a["P"], p_r30_6a["g0"], p_r30_6a["g1"], p_r30_6a["g4"]
    )

    # Full ChemBio R30-1B (`6c`): Real 1UBQ 3D Fold `P (8 x 8 = 64)` + `g_{0,1,4} (192)` + Allosteric MWC `r_a=1 (256)` = 512p!
    G_ubq_8, _ = build_pdb_kirchhoff_green_propagator(d, 8, "1UBQ", device=device, dtype=t.float64)
    p_r30_1b = init_chembio_pdb_allosteric_params(d, d, 8, 8, r_a=1, seed=3016, device=device, dtype=t.float64, include_allostery=True)
    n_p_r30_1b = sum(v.numel() for v in p_r30_1b.values())
    # MANDATORY CHARTER & PROMPT ASSERTION: total trainable params of R30-1B at 64x64 <= 512!
    assert n_p_r30_1b <= 512, f"Budget violation: R30-1B has {n_p_r30_1b} > 512 params!"
    W_r30_1b_base = materialize_pdb_fold_W_for_rank_audit_only(
        G_ubq_8, G_ubq_8, p_r30_1b["P"], p_r30_1b["g0"], p_r30_1b["g1"], p_r30_1b["g4"]
    )
    # Also evaluate effective substrate-conditioned operator `diag(alpha_out(x)) W_fold diag(alpha_in(x))` on a probe substrate:
    x_probe = t.randn(1, d, generator=g, dtype=t.float64).to(device)
    _, c_probe = chembio_pdb_allosteric_fwd(x_probe, G_ubq_8, G_ubq_8, p_r30_1b)
    W_r30_1b_active = c_probe["alpha_out"].squeeze(0).unsqueeze(1) * W_r30_1b_base * c_probe["alpha_in"].squeeze(0).unsqueeze(0)

    def _rec(W: t.Tensor, n_p: int) -> dict:
        er, rk, smax, smin = V29.shannon_erank(W)
        return {
            "num_params": n_p,
            "compression_ratio_x": round(float(dense_p) / float(n_p), 3),
            "matrix_rank_fp64": rk,
            "full_rank_pct": round(100.0 * rk / float(d), 2),
            "erank_fp64": round(er, 4),
            "sigma_max": round(smax, 6),
            "sigma_min": round(smin, 8),
        }

    res = {
        "Full_Dense_64x64": _rec(W_dense, dense_p),
        "Flat_LoRA_r4_512p": _rec(W_lora, 512),
        "Physics_R29_1A_ScreenedGravity_513p": _rec(W_r29_1a, sum(v.numel() for v in p_r29_1a.values())),
        "Physics_R29_1B_Flat1D_GreenRidge_508p": _rec(W_r29_1b, 19 * 20 + 2 * d),
        "Chem_R30_1A_MorsePauli_Homeo_515p": _rec(W_r30_1a, n_p_r30_1a),
        "BioTopo_R30_6a_RealPDB_1UBQ_FoldRidge014_Static_512p": _rec(W_r30_6a, n_p_6a),
        "ChemBio_R30_1B_RealPDB_1UBQ_Fold_HBond_Allosteric_MWC_512p": {
            **_rec(W_r30_1b_active, n_p_r30_1b),
            "base_unmodulated_rank_fp64": int(t.linalg.matrix_rank(W_r30_1b_base).item()),
            "param_breakdown": {k: int(v.numel()) for k, v in p_r30_1b.items()},
            "strict_le_512_budget_verified": (n_p_r30_1b <= 512),
        },
    }
    assert res["Flat_LoRA_r4_512p"]["matrix_rank_fp64"] == 4
    assert res["Chem_R30_1A_MorsePauli_Homeo_515p"]["matrix_rank_fp64"] == 64
    assert res["Chem_R30_1A_MorsePauli_Homeo_515p"]["erank_fp64"] > res["Physics_R29_1A_ScreenedGravity_513p"]["erank_fp64"] + 15.0
    assert res["ChemBio_R30_1B_RealPDB_1UBQ_Fold_HBond_Allosteric_MWC_512p"]["matrix_rank_fp64"] == 64
    return res


# ======================================================================================
# 4. FP64 Exactness Proof for Theorem R30-1A (`0%` Autograd Direct 3D Chem RTRL vs BPTT)
# ======================================================================================
def verify_theorem_r30_1a_forward_rtrl_fp64(
    device: t.device, coupled_clock: bool = True, use_subtractive_adapter: bool = True
) -> dict:
    """
    Parameterizes ALL core projections (`Wq, Wk, Wv, Wphs`, rectangular `24 x 19`, `M = 2` orbital sheets)
    of SongRyeon's Event-Clocked Complex Householder WY recurrence by `Theorem R30-1A` (Chemical Morse-Pauli
    Steric Bond Potential + Turrigiano Row-RMS Homeostasis), and verifies across `2` windows x `4` chunks =
    `128` steps that **Direct 3D-Chemical-Manifold Forward RTRL (`0%` Autograd)** matches `100%` FP64
    Autograd BPTT to `< 1e-13` across EVERY parameter (`X, Y, q, s, raw_r0, raw_sig_b, raw_gam_p, g_homeo`)!
    """
    seed = 3030 + (1 if coupled_clock else 2) + (10 if use_subtractive_adapter else 0)
    t.manual_seed(seed)
    B, Hs, dk, d_in = 2, 3, 8, 19
    M = 2
    C, n_c = 16, 4
    W = C * n_c
    total_L = 2 * W
    d_head = Hs * dk
    phi_bound = 4.0 * math.pi / 9.0
    cdtype = t.complex128

    t.set_grad_enabled(False)
    pchem = {
        "Wq": init_chem_morse_pauli_homeo_params(d_head, d_in, M, seed + 101, device, t.float64, target_std=0.22, include_q=True),
        "Wk": init_chem_morse_pauli_homeo_params(d_head, d_in, M, seed + 202, device, t.float64, target_std=0.22, include_q=True),
        "Wv": init_chem_morse_pauli_homeo_params(d_head, d_in, M, seed + 303, device, t.float64, target_std=0.22, include_q=True),
        "Wphs": init_chem_morse_pauli_homeo_params(d_head, d_in, M, seed + 404, device, t.float64, target_std=0.22, include_q=True),
    }
    # Perturb g_homeo slightly away from uniform so every row has distinct homeostatic gain in FP64 test:
    for i_m, m_name in enumerate(pchem):
        pchem[m_name]["g_homeo"] = (
            pchem[m_name]["g_homeo"] * t.linspace(0.82 + 0.03 * i_m, 1.18 + 0.02 * i_m, d_head, dtype=t.float64, device=device)
        ).contiguous()

    Wphi = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    bphi = t.linspace(-0.5, 0.5, d_head, dtype=t.float64, device=device)
    Wb = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    bb = t.linspace(-1.2, -2.4, Hs, dtype=t.float64, device=device)
    We = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    be = t.linspace(-1.0, -2.2, Hs, dtype=t.float64, device=device)
    nu_h = t.complex(
        t.tensor([-0.08, -0.03, -0.01], dtype=t.float64, device=device),
        t.tensor([0.25, -0.18, 0.09], dtype=t.float64, device=device),
    )

    x_raw = t.randn(B, total_L, d_in - 1, dtype=t.float64, device=device) * 0.65
    s_ch = F.relu(x_raw.norm(dim=-1, keepdim=True) - 2.2)
    x_all = t.cat([x_raw, s_ch], dim=-1)
    dy_all = t.randn(B, total_L, d_head, dtype=t.float64, device=device) * 0.30

    adapter = V28.GateSeparatedSubtractiveAdapter(d_in, device=device, dtype=t.float64) if use_subtractive_adapter else None
    xc_wins = []
    for w_idx in range(2):
        xw = x_all[:, w_idx * W : (w_idx + 1) * W]
        xc_wins.append(adapter.adapt_window(xw, update_ema=True) if adapter is not None else xw)
    xc_all = t.cat(xc_wins, dim=1)

    # --- A) 0% Autograd Direct 3D-Chemical-Manifold Forward RTRL ---
    g_sk = t.Generator(device="cpu").manual_seed(seed + 55)
    U_L, _ = V28.sample_dual_hadamard_sketches(B, Hs, dk, m_L=dk, m_A=dk, device=device, dtype=t.float64, generator=g_sk)
    U_L_c = U_L.to(cdtype)
    S_cur = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tr_Wk = init_chem_3d_manifold_rtrl_trace(B, Hs, dk, dk, M, d_in, cdtype, device)
    tr_Wv = init_chem_3d_manifold_rtrl_trace(B, Hs, dk, dk, M, d_in, cdtype, device)
    tr_Wphs = init_chem_3d_manifold_rtrl_trace(B, Hs, dk, dk, M, d_in, cdtype, device)
    EWb = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device)
    Ebb = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    EWe = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device) if not coupled_clock else None
    Ebe = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device) if not coupled_clock else None

    tot_chem = {m_name: {k: t.zeros_like(v) for k, v in pchem[m_name].items()} for m_name in pchem}
    tot_dense = {
        "Wphi": t.zeros_like(Wphi),
        "bphi": t.zeros_like(bphi),
        "Wb": t.zeros_like(Wb),
        "bb": t.zeros_like(bb),
        "We": t.zeros_like(We),
        "be": t.zeros_like(be),
    }
    y_wins = []
    eye_dk = t.eye(dk, device=device, dtype=cdtype)

    for w_idx in range(2):
        xw_gate = x_all[:, w_idx * W : (w_idx + 1) * W]
        xw_cont = xc_wins[w_idx]
        dyw = dy_all[:, w_idx * W : (w_idx + 1) * W]

        Wq_mat, aux_q = materialize_chem_morse_pauli_homeo_W(pchem["Wq"], return_aux=True)
        Wk_mat, aux_k = materialize_chem_morse_pauli_homeo_W(pchem["Wk"], return_aux=True)
        Wv_mat, aux_v = materialize_chem_morse_pauli_homeo_W(pchem["Wv"], return_aux=True)
        Wphs_mat, aux_p = materialize_chem_morse_pauli_homeo_W(pchem["Wphs"], return_aux=True)

        Qr = F.linear(xw_cont, Wq_mat).view(B, W, Hs, dk).transpose(1, 2)
        Kr_raw = F.linear(xw_cont, Wk_mat).view(B, W, Hs, dk).transpose(1, 2)
        Vr = F.linear(xw_cont, Wv_mat).view(B, W, Hs, dk).transpose(1, 2)

        tK = t.tanh(Kr_raw)
        nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        uK = tK / nK

        ba_w = t.sigmoid(F.linear(xw_gate, Wb, bb)).transpose(1, 2)
        ea_w = ba_w if coupled_clock else t.sigmoid(F.linear(xw_gate, We, be)).transpose(1, 2)

        phs_raw = F.linear(xw_cont, Wphs_mat).view(B, W, Hs, dk).transpose(1, 2)
        th_phs = t.tanh(phs_raw)
        phi_k = phi_bound * th_phs
        dphi_dz = phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phi_k), phi_k)
        Kw = uK.to(cdtype) * rot
        Qw = Qr.to(cdtype) * rot
        Vw = Vr.to(cdtype)

        phir_lin = F.linear(xw_cont, Wphi, bphi).view(B, W, Hs, dk).transpose(1, 2)
        th_phir = t.tanh(phir_lin)
        phi_r = phi_bound * th_phir
        dphir_dz = phi_bound * (1.0 - th_phir * th_phir)
        rot_r = t.polar(t.ones_like(phi_r), -phi_r)

        Rw, S_cur, cb = V27.causal_wy_event_clocked_fwd(Kw, Vw, Qw, ba_w, ea_w, nu_h, S_cur, chunk_size=C, return_cache=True)
        z_rot = Rw * rot_r
        yw = z_rot.real.transpose(1, 2).reshape(B, W, d_head)
        y_wins.append(yw)

        dy_h = dyw.view(B, W, Hs, dk).transpose(1, 2)
        G_R_out = dy_h.to(cdtype) * rot_r.conj()
        dphi_r = (dy_h * z_rot.imag) * dphir_dz
        tot_dense["Wphi"] += t.einsum("bhld,blp->hdp", dphi_r, xw_cont).reshape(d_head, d_in)
        tot_dense["bphi"] += dphi_r.sum(dim=(0, 2)).reshape(d_head)

        (S_prev_all, Ka, Qa, ba, ea, _, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        lp1_c, le_c, lC_c = lam_pow1.conj(), lam_end.conj(), lam_C.conj()
        gRa = G_R_out.reshape(B, Hs, n_c, C, dk)
        ba_row, ba_col = ba.unsqueeze(-2).to(cdtype), ba.unsqueeze(-1).to(cdtype)
        Qa_c, Ka_c, Sp_c = Qa.conj(), Ka.conj(), S_prev_all.conj()
        Mc_H, Tinv_H, Ue_H = M_causal_all.conj().transpose(-1, -2), T_inv_all.conj().transpose(-1, -2), U_err_all.conj().transpose(-1, -2)

        g_U_local = t.matmul(Mc_H, gRa)
        local_GS_q = t.matmul((lp1_c * gRa).transpose(-1, -2), Qa_c)
        g_rhs_list, K_GS_list, GS_after_list = [None] * n_c, [None] * n_c, [None] * n_c
        GS_next = t.zeros(B, Hs, dk, dk, device=device, dtype=cdtype)
        for idx_c in range(n_c - 1, -1, -1):
            GS_after_list[idx_c] = GS_next
            K_GS = t.matmul(Ka[:, :, idx_c], GS_next.transpose(-1, -2))
            K_GS_list[idx_c] = K_GS
            g_U = g_U_local[:, :, idx_c] + le_c[:, :, idx_c] * ba_col[:, :, idx_c] * K_GS
            g_rhs = t.matmul(Tinv_H[:, :, idx_c], g_U)
            g_rhs_list[idx_c] = g_rhs
            GS_next = lC_c[:, :, idx_c] * GS_next + local_GS_q[:, :, idx_c] - t.matmul((lp1_c[:, :, idx_c] * g_rhs).transpose(-1, -2), Ka_c[:, :, idx_c])
        GS_0 = GS_next
        g_rhs_all = t.stack(g_rhs_list, dim=2)
        K_GS_all = t.stack(K_GS_list, dim=2)
        GS_after_all = t.stack(GS_after_list, dim=2)

        strict_m5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
        causal_m5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
        g_M = t.matmul(gRa, Ue_H) * causal_m5
        g_LS = (-t.matmul(g_rhs_all, Ue_H)) * strict_m5
        gM_t, gLS_t = g_M * L_causal.conj(), g_LS * L_strict.conj()

        dBa_write = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(-2) + ((lam_end * U_err_all) * K_GS_all.conj()).real.sum(-1)
        g_QKh, g_KKh = gM_t * ba_row, gLS_t * ba_row
        dQa = (lp1_c * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)).reshape(B, Hs, W, dk)
        dKa = (
            -lp1_c * t.matmul(g_rhs_all, Sp_c)
            + t.matmul(g_QKh.conj().transpose(-1, -2), Qa)
            + t.matmul(g_KKh + g_KKh.conj().transpose(-1, -2), Ka)
            + t.matmul(lam_end * ba_col * U_err_all, GS_after_all.conj())
        ).reshape(B, Hs, W, dk)
        dVa = g_rhs_all.reshape(B, Hs, W, dk)

        QSp = t.matmul(Qa, S_prev_all.transpose(-1, -2))
        KSp = t.matmul(Ka, S_prev_all.transpose(-1, -2))
        c_lp1 = ((gRa.conj() * QSp - g_rhs_all.conj() * KSp).sum(-1)) * lam_pow1.squeeze(-1)
        F_ts = (g_M.conj() * (ba_row * QKh_all) + g_LS.conj() * (ba_row * KKh_all)) * L_strict
        c_lC_last = (GS_after_all.conj() * S_prev_all).sum((-1, -2)) * lam_C.squeeze(-1).squeeze(-1)
        E_s = ba.to(cdtype) * (U_err_all * K_GS_all.conj()).sum(-1) * lam_end.squeeze(-1)
        c_g = c_lp1 + (F_ts.sum(-1) - F_ts.sum(-2)) - E_s
        c_g[..., -1] = c_g[..., -1] + c_lC_last + E_s.sum(-1)
        rev_cg = t.flip(t.cumsum(t.flip(c_g, dims=[-1]), dim=-1), dims=[-1])
        dEta_clock = (nu_h.view(1, Hs, 1, 1) * rev_cg).real

        if coupled_clock:
            dBeta_raw = ((dBa_write + dEta_clock) * (ba * (1.0 - ba))).reshape(B, Hs, W)
            dEta_raw = None
        else:
            dBeta_raw = (dBa_write * (ba * (1.0 - ba))).reshape(B, Hs, W)
            dEta_raw = (dEta_clock * (ea * (1.0 - ea))).reshape(B, Hs, W)

        dQr = (dQa.conj() * rot).real
        dK_real = (dKa.conj() * rot).real
        dphs_intra = ((dQa.conj() * (1j * Qw) + dKa.conj() * (1j * Kw)).real) * dphi_dz
        dVr = dVa.real
        dtK = (dK_real - uK * (dK_real * uK).sum(-1, keepdim=True)) / nK
        dKr_raw = dtK * (1.0 - tK * tK)

        dWq_in = t.einsum("bhld,blp->hdp", dQr, xw_cont).reshape(d_head, d_in)
        dWk_in = t.einsum("bhld,blp->hdp", dKr_raw, xw_cont).reshape(d_head, d_in)
        dWv_in = t.einsum("bhld,blp->hdp", dVr, xw_cont).reshape(d_head, d_in)
        dWphs_in = t.einsum("bhld,blp->hdp", dphs_intra, xw_cont).reshape(d_head, d_in)

        for m_name, dW_in, aux_m in (
            ("Wq", dWq_in, aux_q),
            ("Wk", dWk_in, aux_k),
            ("Wv", dWv_in, aux_v),
            ("Wphs", dWphs_in, aux_p),
        ):
            g_in = grad_chem_morse_pauli_homeo_from_dW(dW_in, pchem[m_name], aux=aux_m)
            for k_p, gv in g_in.items():
                tot_chem[m_name][k_p] += gv

        # Cross-window Direct 3D-Chemical-Manifold Forward RTRL (`0%` Autograd):
        G_L = t.matmul(U_L_c, GS_0)
        w_all = lam_end * ba_col
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
        A_all = lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)
        A_after = [None] * n_c
        A_suf = None
        for idx_c in range(n_c - 1, -1, -1):
            if A_suf is None:
                A_after[idx_c] = eye_dk.view(1, 1, dk, dk).expand(B, Hs, dk, dk)
                A_suf = A_all[:, :, idx_c]
            else:
                A_after[idx_c] = A_suf
                A_suf = t.matmul(A_all[:, :, idx_c], A_suf)
        A_after_t = t.stack(A_after, dim=2)
        W_eff_prop = t.matmul(W_eff, A_after_t)

        Omega_v = U_L_c.unsqueeze(2).unsqueeze(-1) * W_eff_prop.reshape(B, Hs, W, 1, 1, dk)
        gWv_cr = readout_and_advance_chem_3d_manifold_rtrl_trace(G_L, A_suf, Omega_v, xw_cont, pchem["Wv"], tr_Wv)
        for k_p, gv in gWv_cr.items():
            tot_chem["Wv"][k_p] += gv

        S_tilde_prev = t.matmul(U_L_c.unsqueeze(2), S_prev_all)
        U_tilde_err = t.matmul(U_err_all, U_L_c.transpose(-1, -2).unsqueeze(2))
        Ls_beta = L_strict * ba_row
        P_all = lam_pow1.unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + t.matmul(
            Ls_beta, (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)
        ).view(B, Hs, n_c, C, dk, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)).view(B, Hs, n_c, C, dk, dk)
        A_t_to_win = t.matmul(lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut, A_after_t.unsqueeze(3))
        R_prop = ba_col.unsqueeze(-1) * A_t_to_win

        Phi_plus = -P_all.unsqueeze(-1) * W_eff_prop.unsqueeze(4).unsqueeze(4)
        Phi_minus = U_tilde_err.unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(4)
        rho_rot = rot.reshape(B, Hs, n_c, C, 1, dk, 1)
        Psi = rho_rot * Phi_plus + rho_rot.conj() * Phi_minus
        sa7 = ((1.0 - tK * tK) / nK).reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)
        uK7 = uK.reshape(B, Hs, n_c, C, dk).to(cdtype)
        uPsi = (Psi * uK7.unsqueeze(4).unsqueeze(-1)).sum(dim=-2, keepdim=True)
        Omega_k = (sa7 * (Psi - uPsi * uK7.unsqueeze(4).unsqueeze(-1))).reshape(B, Hs, W, dk, dk, dk)

        gWk_cr = readout_and_advance_chem_3d_manifold_rtrl_trace(G_L, A_suf, Omega_k, xw_cont, pchem["Wk"], tr_Wk)
        for k_p, gv in gWk_cr.items():
            tot_chem["Wk"][k_p] += gv

        Kc_e = Ka.unsqueeze(4).unsqueeze(-1)
        Omega_phs = ((1j * Kc_e * Phi_plus - 1j * Kc_e.conj() * Phi_minus) * dphi_dz.reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)).reshape(B, Hs, W, dk, dk, dk)
        gWphs_cr = readout_and_advance_chem_3d_manifold_rtrl_trace(G_L, A_suf, Omega_phs, xw_cont, pchem["Wphs"], tr_Wphs)
        for k_p, gv in gWphs_cr.items():
            tot_chem["Wphs"][k_p] += gv

        tot_dense["Wb"] += t.einsum("bhl,blp->hp", dBeta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L.conj(), EWb).real
        tot_dense["bb"] += dBeta_raw.sum((0, 2)) + (G_L.conj() * Ebb).real.sum((0, -1, -2))
        if not coupled_clock:
            tot_dense["We"] += t.einsum("bhl,blp->hp", dEta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L.conj(), EWe).real
            tot_dense["be"] += dEta_raw.sum((0, 2)) + (G_L.conj() * Ebe).real.sum((0, -1, -2))

        q_beta_prop = t.matmul(lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff), A_after_t)
        Inj_write = U_tilde_err.unsqueeze(-1) * q_beta_prop.unsqueeze(-2)
        Pk = (P_all * Ka.unsqueeze(-2)).sum(-1, keepdim=True)
        Inj_clock = nu_h.view(1, Hs, 1, 1, 1, 1) * t.matmul(P_all - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2), A_t_to_win)
        dba = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(cdtype)
        Om_b = dba * (Inj_write + Inj_clock) if coupled_clock else dba * Inj_write

        def _adv_gate(EW_p, Eb_p, Om_g):
            Om_r = t.view_as_real(Om_g.reshape(B, Hs, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs * dk * dk * 2)
            dEW = t.view_as_complex(t.bmm(xw_gate.transpose(1, 2), Om_r).view(B, d_in, Hs, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
            return (
                t.matmul(EW_p.reshape(B, Hs, dk * d_in, dk), A_suf).view(B, Hs, dk, d_in, dk) + dEW,
                t.matmul(Eb_p, A_suf) + Om_g.reshape(B, Hs, W, dk, dk).sum(2),
            )

        EWb, Ebb = _adv_gate(EWb, Ebb, Om_b)
        if not coupled_clock:
            dea = (ea * (1.0 - ea)).unsqueeze(-1).unsqueeze(-1).to(cdtype)
            EWe, Ebe = _adv_gate(EWe, Ebe, dea * Inj_clock)

    y_rtrl = t.cat(y_wins, dim=1)

    # --- B) 100% FP64 Step-by-Step Autograd BPTT Ground Truth ---
    t.set_grad_enabled(True)
    ag_chem = {m_name: {k: v.clone().requires_grad_(True) for k, v in pchem[m_name].items()} for m_name in pchem}
    ag_dense = {
        "Wphi": Wphi.clone().requires_grad_(True),
        "bphi": bphi.clone().requires_grad_(True),
        "Wb": Wb.clone().requires_grad_(True),
        "bb": bb.clone().requires_grad_(True),
    }
    if not coupled_clock:
        ag_dense["We"] = We.clone().requires_grad_(True)
        ag_dense["be"] = be.clone().requires_grad_(True)

    Wq_a = materialize_chem_morse_pauli_homeo_W(ag_chem["Wq"])
    Wk_a = materialize_chem_morse_pauli_homeo_W(ag_chem["Wk"])
    Wv_a = materialize_chem_morse_pauli_homeo_W(ag_chem["Wv"])
    Wphs_a = materialize_chem_morse_pauli_homeo_W(ag_chem["Wphs"])

    Qr_a = F.linear(xc_all, Wq_a).view(B, total_L, Hs, dk).transpose(1, 2)
    Kr_a = F.linear(xc_all, Wk_a).view(B, total_L, Hs, dk).transpose(1, 2)
    Vr_a = F.linear(xc_all, Wv_a).view(B, total_L, Hs, dk).transpose(1, 2)
    tK_a = t.tanh(Kr_a)
    K_real_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ba_a = t.sigmoid(F.linear(x_all, ag_dense["Wb"], ag_dense["bb"])).transpose(1, 2)
    ea_a = ba_a if coupled_clock else t.sigmoid(F.linear(x_all, ag_dense["We"], ag_dense["be"])).transpose(1, 2)

    phi_a = phi_bound * t.tanh(F.linear(xc_all, Wphs_a).view(B, total_L, Hs, dk).transpose(1, 2))
    rot_a = t.polar(t.ones_like(phi_a), phi_a)
    Ka_a = K_real_a.to(cdtype) * rot_a
    Qa_a = Qr_a.to(cdtype) * rot_a
    Va_a = Vr_a.to(cdtype)
    phir_a = phi_bound * t.tanh(F.linear(xc_all, ag_dense["Wphi"], ag_dense["bphi"]).view(B, total_L, Hs, dk).transpose(1, 2))
    rotr_a = t.polar(t.ones_like(phir_a), -phir_a)

    S_a = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rs_a = []
    for s_idx in range(total_L):
        lam_s = t.exp(nu_h.view(1, Hs, 1, 1) * ea_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1))
        ks, vs, qs = Ka_a[:, :, s_idx], Va_a[:, :, s_idx], Qa_a[:, :, s_idx]
        bs = ba_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1)
        S_pre = lam_s * S_a
        u_s = vs - t.matmul(S_pre, ks.unsqueeze(-1)).squeeze(-1)
        S_a = S_pre + bs * (u_s.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        rs_a.append(t.matmul(S_a, qs.unsqueeze(-1)).squeeze(-1))
    R_ag = t.stack(rs_a, dim=2)
    y_ag = (R_ag * rotr_a).real.transpose(1, 2).reshape(B, total_L, d_head)
    ((y_ag * dy_all).sum()).backward()
    t.set_grad_enabled(False)

    y_err = float((y_rtrl - y_ag.detach()).abs().max().item())
    errs_chem = {}
    for m_name in ag_chem:
        for k_p, v_ag in ag_chem[m_name].items():
            errs_chem[f"{m_name}.{k_p}"] = float((tot_chem[m_name][k_p] - v_ag.grad.detach()).abs().max().item())
    errs_dense = {k: float((tot_dense[k] - ag_dense[k].grad.detach()).abs().max().item()) for k in ag_dense}

    max_chem_err = max(errs_chem.values())
    max_all_err = max(max_chem_err, max(errs_dense.values()))
    assert y_err < 1e-13 and max_all_err < 1e-13, (
        f"Theorem R30-1A FP64 mismatch: y={y_err}, max={max_all_err}, errs_chem={errs_chem}"
    )
    return {
        "forward_y_max_abs_err_fp64": y_err,
        "max_chem_homeo_param_grad_abs_err_fp64": max_chem_err,
        "max_all_param_grad_abs_err_fp64": max_all_err,
        "per_chem_homeo_param_max_abs_err_fp64": errs_chem,
        "per_aux_param_max_abs_err_fp64": errs_dense,
    }


# ======================================================================================
# 5. FP64 Exactness Proof for Theorem R30-1B (Real PDB Fold + i+4 Pitch + Allosteric MWC RTRL)
# ======================================================================================
def verify_theorem_r30_1b_pdb_allosteric_rtrl_fp64(
    device: t.device,
    d_in: int = 24,
    pdb_code: str = "1UBQ",
    r_a: int = 2,
) -> dict:
    """
    Verifies **Matrix-Free Anchor + Allosteric-Pocket Forward RTRL (`Theorem R30-1B`, `0%` Autograd)**
    against `100%` FP64 step-by-step Autograd BPTT across `2` windows x `4` chunks = `128` steps:
      - Tests Square (`24 x 24`, `1UBQ`, `r_a = 2`), Tall Rectangular (`24 x 17`, `1UBQ`, `r_a = 1`),
        AND Wide Rectangular (`16 x 23`, `4AKE`, `r_a = 2`)!
      - NEVER materializes `W_fold in R^{d_out x d_in}` in forward, intra-window backward, OR cross-window RTRL!
      - Verifies ALL 8 parameter tensors `(P, g0, g1, g4, U_in, V_in, U_out, V_out)` across `Wq, Wk, Wv, Wphs`
        to `< 1e-13`!
    """
    is_wide = (d_in > 20 and d_in != 24)
    Hs = 2 if is_wide else 3
    dk = 8
    d_head = Hs * dk
    k_L = min(d_head, 7)
    k_R = min(d_in, 6)
    seed = 3060 + d_in * 5 + r_a
    t.manual_seed(seed)

    B, C, n_c = 2, 16, 4
    W = C * n_c
    total_L = 2 * W
    phi_bound = 4.0 * math.pi / 9.0
    cdtype = t.complex128

    t.set_grad_enabled(False)
    G_L_b, meta_L = build_pdb_kirchhoff_green_propagator(d_head, k_L, pdb_code, device=device, dtype=t.float64)
    G_R_b, meta_R = build_pdb_kirchhoff_green_propagator(d_in, k_R, pdb_code, device=device, dtype=t.float64)

    p1b = {
        "Wq": init_chembio_pdb_allosteric_params(d_head, d_in, k_L, k_R, r_a, seed + 11, device, t.float64, target_std=0.22, include_allostery=True),
        "Wk": init_chembio_pdb_allosteric_params(d_head, d_in, k_L, k_R, r_a, seed + 22, device, t.float64, target_std=0.22, include_allostery=True),
        "Wv": init_chembio_pdb_allosteric_params(d_head, d_in, k_L, k_R, r_a, seed + 33, device, t.float64, target_std=0.22, include_allostery=True),
        "Wphs": init_chembio_pdb_allosteric_params(d_head, d_in, k_L, k_R, r_a, seed + 44, device, t.float64, target_std=0.22, include_allostery=True),
    }
    # Boost U_in, U_out amplitude in FP64 proof (`0.35` instead of `0.12`) so nonlinear MWC tanh cross-terms
    # operate strongly in curved regime and expose even a 1e-12 bug immediately:
    for m_name in p1b:
        p1b[m_name]["U_in"] = (p1b[m_name]["U_in"] * 3.0).contiguous()
        p1b[m_name]["U_out"] = (p1b[m_name]["U_out"] * 3.0).contiguous()

    Wphi = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    bphi = t.linspace(-0.5, 0.5, d_head, dtype=t.float64, device=device)
    Wb = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    bb = t.linspace(-1.2, -2.4, Hs, dtype=t.float64, device=device)
    nu_h = t.complex(
        t.linspace(-0.08, -0.015, Hs, dtype=t.float64, device=device),
        t.linspace(0.24, -0.14, Hs, dtype=t.float64, device=device),
    )

    x_raw = t.randn(B, total_L, d_in - 1, dtype=t.float64, device=device) * 0.65
    s_ch = F.relu(x_raw.norm(dim=-1, keepdim=True) - 2.2)
    x_all = t.cat([x_raw, s_ch], dim=-1)
    dy_all = t.randn(B, total_L, d_head, dtype=t.float64, device=device) * 0.30

    adapter = V28.GateSeparatedSubtractiveAdapter(d_in, device=device, dtype=t.float64)
    xc_wins = [adapter.adapt_window(x_all[:, w_i * W : (w_i + 1) * W], update_ema=True) for w_i in range(2)]
    xc_all = t.cat(xc_wins, dim=1)

    # --- A) 0% Autograd Matrix-Free Anchor + Allosteric-Pocket Forward RTRL ---
    g_sk = t.Generator(device="cpu").manual_seed(seed + 99)
    U_L, _ = V28.sample_dual_hadamard_sketches(B, Hs, dk, m_L=dk, m_A=dk, device=device, dtype=t.float64, generator=g_sk)
    U_L_c = U_L.to(cdtype)
    S_cur = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tr_Wv = init_chembio_allosteric_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, r_a, cdtype, device)
    tr_Wk = init_chembio_allosteric_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, r_a, cdtype, device)
    tr_Wphs = init_chembio_allosteric_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, r_a, cdtype, device)
    EWb = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device)
    Ebb = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tot_1b = {m_name: {k: t.zeros_like(v) for k, v in p1b[m_name].items()} for m_name in p1b}
    tot_aux = {"Wphi": t.zeros_like(Wphi), "bphi": t.zeros_like(bphi), "Wb": t.zeros_like(Wb), "bb": t.zeros_like(bb)}
    y_wins = []
    eye_dk = t.eye(dk, device=device, dtype=cdtype)

    for w_idx in range(2):
        xw_gate = x_all[:, w_idx * W : (w_idx + 1) * W]
        xw_cont = xc_wins[w_idx]
        dyw = dy_all[:, w_idx * W : (w_idx + 1) * W]

        Qr_f, c_q = chembio_pdb_allosteric_fwd(xw_cont, G_L_b, G_R_b, p1b["Wq"])
        Kr_f, c_k = chembio_pdb_allosteric_fwd(xw_cont, G_L_b, G_R_b, p1b["Wk"])
        Vr_f, c_v = chembio_pdb_allosteric_fwd(xw_cont, G_L_b, G_R_b, p1b["Wv"])
        phs_f, c_p = chembio_pdb_allosteric_fwd(xw_cont, G_L_b, G_R_b, p1b["Wphs"])

        Qr = Qr_f.view(B, W, Hs, dk).transpose(1, 2)
        Kr_raw = Kr_f.view(B, W, Hs, dk).transpose(1, 2)
        Vr = Vr_f.view(B, W, Hs, dk).transpose(1, 2)
        phs_raw = phs_f.view(B, W, Hs, dk).transpose(1, 2)

        tK = t.tanh(Kr_raw)
        nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        uK = tK / nK
        ba_w = t.sigmoid(F.linear(xw_gate, Wb, bb)).transpose(1, 2)

        th_phs = t.tanh(phs_raw)
        phi_k = phi_bound * th_phs
        dphi_dz = phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phi_k), phi_k)
        Kw = uK.to(cdtype) * rot
        Qw = Qr.to(cdtype) * rot
        Vw = Vr.to(cdtype)

        phir_lin = F.linear(xw_cont, Wphi, bphi).view(B, W, Hs, dk).transpose(1, 2)
        th_phir = t.tanh(phir_lin)
        phi_r = phi_bound * th_phir
        dphir_dz = phi_bound * (1.0 - th_phir * th_phir)
        rot_r = t.polar(t.ones_like(phi_r), -phi_r)

        Rw, S_cur, cb = V27.causal_wy_event_clocked_fwd(Kw, Vw, Qw, ba_w, ba_w, nu_h, S_cur, chunk_size=C, return_cache=True)
        z_rot = Rw * rot_r
        yw = z_rot.real.transpose(1, 2).reshape(B, W, d_head)
        y_wins.append(yw)

        dy_h = dyw.view(B, W, Hs, dk).transpose(1, 2)
        G_R_out = dy_h.to(cdtype) * rot_r.conj()
        dphi_r = (dy_h * z_rot.imag) * dphir_dz
        tot_aux["Wphi"] += t.einsum("bhld,blp->hdp", dphi_r, xw_cont).reshape(d_head, d_in)
        tot_aux["bphi"] += dphi_r.sum(dim=(0, 2)).reshape(d_head)

        (S_prev_all, Ka, Qa, ba, _, _, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        lp1_c, le_c, lC_c = lam_pow1.conj(), lam_end.conj(), lam_C.conj()
        gRa = G_R_out.reshape(B, Hs, n_c, C, dk)
        ba_row, ba_col = ba.unsqueeze(-2).to(cdtype), ba.unsqueeze(-1).to(cdtype)
        Qa_c, Ka_c, Sp_c = Qa.conj(), Ka.conj(), S_prev_all.conj()
        Mc_H, Tinv_H, Ue_H = M_causal_all.conj().transpose(-1, -2), T_inv_all.conj().transpose(-1, -2), U_err_all.conj().transpose(-1, -2)

        g_U_local = t.matmul(Mc_H, gRa)
        local_GS_q = t.matmul((lp1_c * gRa).transpose(-1, -2), Qa_c)
        g_rhs_list, K_GS_list, GS_after_list = [None] * n_c, [None] * n_c, [None] * n_c
        GS_next = t.zeros(B, Hs, dk, dk, device=device, dtype=cdtype)
        for idx_c in range(n_c - 1, -1, -1):
            GS_after_list[idx_c] = GS_next
            K_GS = t.matmul(Ka[:, :, idx_c], GS_next.transpose(-1, -2))
            K_GS_list[idx_c] = K_GS
            g_U = g_U_local[:, :, idx_c] + le_c[:, :, idx_c] * ba_col[:, :, idx_c] * K_GS
            g_rhs = t.matmul(Tinv_H[:, :, idx_c], g_U)
            g_rhs_list[idx_c] = g_rhs
            GS_next = lC_c[:, :, idx_c] * GS_next + local_GS_q[:, :, idx_c] - t.matmul((lp1_c[:, :, idx_c] * g_rhs).transpose(-1, -2), Ka_c[:, :, idx_c])
        GS_0 = GS_next
        g_rhs_all = t.stack(g_rhs_list, dim=2)
        K_GS_all = t.stack(K_GS_list, dim=2)
        GS_after_all = t.stack(GS_after_list, dim=2)

        strict_m5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
        causal_m5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
        g_M = t.matmul(gRa, Ue_H) * causal_m5
        g_LS = (-t.matmul(g_rhs_all, Ue_H)) * strict_m5
        gM_t, gLS_t = g_M * L_causal.conj(), g_LS * L_strict.conj()

        dBa_write = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(-2) + ((lam_end * U_err_all) * K_GS_all.conj()).real.sum(-1)
        g_QKh, g_KKh = gM_t * ba_row, gLS_t * ba_row
        dQa = (lp1_c * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)).reshape(B, Hs, W, dk)
        dKa = (
            -lp1_c * t.matmul(g_rhs_all, Sp_c)
            + t.matmul(g_QKh.conj().transpose(-1, -2), Qa)
            + t.matmul(g_KKh + g_KKh.conj().transpose(-1, -2), Ka)
            + t.matmul(lam_end * ba_col * U_err_all, GS_after_all.conj())
        ).reshape(B, Hs, W, dk)
        dVa = g_rhs_all.reshape(B, Hs, W, dk)

        QSp = t.matmul(Qa, S_prev_all.transpose(-1, -2))
        KSp = t.matmul(Ka, S_prev_all.transpose(-1, -2))
        c_lp1 = ((gRa.conj() * QSp - g_rhs_all.conj() * KSp).sum(-1)) * lam_pow1.squeeze(-1)
        F_ts = (g_M.conj() * (ba_row * QKh_all) + g_LS.conj() * (ba_row * KKh_all)) * L_strict
        c_lC_last = (GS_after_all.conj() * S_prev_all).sum((-1, -2)) * lam_C.squeeze(-1).squeeze(-1)
        E_s = ba.to(cdtype) * (U_err_all * K_GS_all.conj()).sum(-1) * lam_end.squeeze(-1)
        c_g = c_lp1 + (F_ts.sum(-1) - F_ts.sum(-2)) - E_s
        c_g[..., -1] = c_g[..., -1] + c_lC_last + E_s.sum(-1)
        rev_cg = t.flip(t.cumsum(t.flip(c_g, dims=[-1]), dim=-1), dims=[-1])
        dBeta_raw = ((dBa_write + (nu_h.view(1, Hs, 1, 1) * rev_cg).real) * (ba * (1.0 - ba))).reshape(B, Hs, W)

        # Matrix-free intra-window parameter gradients across `(P, g0, g1, g4, U_in, V_in, U_out, V_out)`:
        dQr_seq = (dQa.conj() * rot).real.transpose(1, 2).reshape(B, W, d_head)
        dK_real = (dKa.conj() * rot).real
        dtK = (dK_real - uK * (dK_real * uK).sum(-1, keepdim=True)) / nK
        dKr_seq = (dtK * (1.0 - tK * tK)).transpose(1, 2).reshape(B, W, d_head)
        dVr_seq = dVa.real.transpose(1, 2).reshape(B, W, d_head)
        dphs_seq = (((dQa.conj() * (1j * Qw) + dKa.conj() * (1j * Kw)).real) * dphi_dz).transpose(1, 2).reshape(B, W, d_head)

        for m_name, dy_seq, c_m in (
            ("Wq", dQr_seq, c_q),
            ("Wk", dKr_seq, c_k),
            ("Wv", dVr_seq, c_v),
            ("Wphs", dphs_seq, c_p),
        ):
            _, g_in = chembio_pdb_allosteric_bwd_intra(
                dy_seq, xw_cont, G_L_b, G_R_b, p1b[m_name], c_m, need_dx=False, need_grads=True
            )
            for k_p, gv in g_in.items():
                tot_1b[m_name][k_p] += gv

        # Cross-window Matrix-Free Anchor + Allosteric-Pocket Forward RTRL (`0%` Autograd):
        G_L_st = t.matmul(U_L_c, GS_0)
        w_all = lam_end * ba_col
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
        A_all = lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)
        A_after = [None] * n_c
        A_suf = None
        for idx_c in range(n_c - 1, -1, -1):
            if A_suf is None:
                A_after[idx_c] = eye_dk.view(1, 1, dk, dk).expand(B, Hs, dk, dk)
                A_suf = A_all[:, :, idx_c]
            else:
                A_after[idx_c] = A_suf
                A_suf = t.matmul(A_all[:, :, idx_c], A_suf)
        A_after_t = t.stack(A_after, dim=2)
        W_eff_prop = t.matmul(W_eff, A_after_t).reshape(B, Hs, W, dk)

        Omega_v = U_L_c.unsqueeze(2).unsqueeze(-1) * W_eff_prop.view(B, Hs, W, 1, 1, dk)
        gWv_cr = readout_and_advance_chembio_allosteric_rtrl(
            G_L_st, A_suf, Omega_v, xw_cont, c_v, G_L_b, G_R_b, p1b["Wv"], tr_Wv
        )
        for k_p, gv in gWv_cr.items():
            tot_1b["Wv"][k_p] += gv

        S_tilde_prev = t.matmul(U_L_c.unsqueeze(2), S_prev_all)
        U_tilde_err = t.matmul(U_err_all, U_L_c.transpose(-1, -2).unsqueeze(2))
        Ls_beta = L_strict * ba_row
        P_all = lam_pow1.unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + t.matmul(
            Ls_beta, (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)
        ).view(B, Hs, n_c, C, dk, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)).view(B, Hs, n_c, C, dk, dk)
        A_t_to_win = t.matmul(lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut, A_after_t.unsqueeze(3))
        R_prop = ba_col.unsqueeze(-1) * A_t_to_win

        Phi_plus = -P_all.unsqueeze(-1) * W_eff_prop.reshape(B, Hs, n_c, C, 1, 1, dk)
        Phi_minus = U_tilde_err.unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(4)
        rho_rot = rot.reshape(B, Hs, n_c, C, 1, dk, 1)
        Psi = rho_rot * Phi_plus + rho_rot.conj() * Phi_minus
        sa7 = ((1.0 - tK * tK) / nK).reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)
        uK7 = uK.reshape(B, Hs, n_c, C, dk).to(cdtype)
        uPsi = (Psi * uK7.unsqueeze(4).unsqueeze(-1)).sum(dim=-2, keepdim=True)
        Omega_k = (sa7 * (Psi - uPsi * uK7.unsqueeze(4).unsqueeze(-1))).reshape(B, Hs, W, dk, dk, dk)

        gWk_cr = readout_and_advance_chembio_allosteric_rtrl(
            G_L_st, A_suf, Omega_k, xw_cont, c_k, G_L_b, G_R_b, p1b["Wk"], tr_Wk
        )
        for k_p, gv in gWk_cr.items():
            tot_1b["Wk"][k_p] += gv

        Kc_e = Ka.unsqueeze(4).unsqueeze(-1)
        Omega_phs = ((1j * Kc_e * Phi_plus - 1j * Kc_e.conj() * Phi_minus) * dphi_dz.reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)).reshape(B, Hs, W, dk, dk, dk)
        gWphs_cr = readout_and_advance_chembio_allosteric_rtrl(
            G_L_st, A_suf, Omega_phs, xw_cont, c_p, G_L_b, G_R_b, p1b["Wphs"], tr_Wphs
        )
        for k_p, gv in gWphs_cr.items():
            tot_1b["Wphs"][k_p] += gv

        tot_aux["Wb"] += t.einsum("bhl,blp->hp", dBeta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L_st.conj(), EWb).real
        tot_aux["bb"] += dBeta_raw.sum((0, 2)) + (G_L_st.conj() * Ebb).real.sum((0, -1, -2))

        q_beta_prop = t.matmul(lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff), A_after_t)
        Inj_write = U_tilde_err.unsqueeze(-1) * q_beta_prop.unsqueeze(-2)
        Pk = (P_all * Ka.unsqueeze(-2)).sum(-1, keepdim=True)
        Inj_clock = nu_h.view(1, Hs, 1, 1, 1, 1) * t.matmul(P_all - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2), A_t_to_win)
        Om_b = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(cdtype) * (Inj_write + Inj_clock)
        Om_r = t.view_as_real(Om_b.reshape(B, Hs, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs * dk * dk * 2)
        dEW = t.view_as_complex(t.bmm(xw_gate.transpose(1, 2), Om_r).view(B, d_in, Hs, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        EWb = t.matmul(EWb.reshape(B, Hs, dk * d_in, dk), A_suf).view(B, Hs, dk, d_in, dk) + dEW
        Ebb = t.matmul(Ebb, A_suf) + Om_b.reshape(B, Hs, W, dk, dk).sum(2)

    y_rtrl = t.cat(y_wins, dim=1)

    # --- B) 100% FP64 Step-by-Step Autograd BPTT Ground Truth ---
    t.set_grad_enabled(True)
    ag_1b = {m_name: {k: v.clone().requires_grad_(True) for k, v in p1b[m_name].items()} for m_name in p1b}
    ag_aux = {
        "Wphi": Wphi.clone().requires_grad_(True),
        "bphi": bphi.clone().requires_grad_(True),
        "Wb": Wb.clone().requires_grad_(True),
        "bb": bb.clone().requires_grad_(True),
    }

    Qr_af, _ = chembio_pdb_allosteric_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wq"])
    Kr_af, _ = chembio_pdb_allosteric_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wk"])
    Vr_af, _ = chembio_pdb_allosteric_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wv"])
    phs_af, _ = chembio_pdb_allosteric_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wphs"])

    Qr_a = Qr_af.view(B, total_L, Hs, dk).transpose(1, 2)
    Kr_a = Kr_af.view(B, total_L, Hs, dk).transpose(1, 2)
    Vr_a = Vr_af.view(B, total_L, Hs, dk).transpose(1, 2)
    tK_a = t.tanh(Kr_a)
    K_real_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ba_a = t.sigmoid(F.linear(x_all, ag_aux["Wb"], ag_aux["bb"])).transpose(1, 2)

    phi_a = phi_bound * t.tanh(phs_af.view(B, total_L, Hs, dk).transpose(1, 2))
    rot_a = t.polar(t.ones_like(phi_a), phi_a)
    Ka_a = K_real_a.to(cdtype) * rot_a
    Qa_a = Qr_a.to(cdtype) * rot_a
    Va_a = Vr_a.to(cdtype)
    phir_a = phi_bound * t.tanh(F.linear(xc_all, ag_aux["Wphi"], ag_aux["bphi"]).view(B, total_L, Hs, dk).transpose(1, 2))
    rotr_a = t.polar(t.ones_like(phir_a), -phir_a)

    S_a = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rs_a = []
    for s_idx in range(total_L):
        lam_s = t.exp(nu_h.view(1, Hs, 1, 1) * ba_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1))
        ks, vs, qs = Ka_a[:, :, s_idx], Va_a[:, :, s_idx], Qa_a[:, :, s_idx]
        bs = ba_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1)
        S_pre = lam_s * S_a
        u_s = vs - t.matmul(S_pre, ks.unsqueeze(-1)).squeeze(-1)
        S_a = S_pre + bs * (u_s.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        rs_a.append(t.matmul(S_a, qs.unsqueeze(-1)).squeeze(-1))
    R_ag = t.stack(rs_a, dim=2)
    y_ag = (R_ag * rotr_a).real.transpose(1, 2).reshape(B, total_L, d_head)
    ((y_ag * dy_all).sum()).backward()
    t.set_grad_enabled(False)

    y_err = float((y_rtrl - y_ag.detach()).abs().max().item())
    errs_1b = {}
    for m_name in ag_1b:
        for k_p, v_ag in ag_1b[m_name].items():
            errs_1b[f"{m_name}.{k_p}"] = float((tot_1b[m_name][k_p] - v_ag.grad.detach()).abs().max().item())
    errs_aux = {k: float((tot_aux[k] - ag_aux[k].grad.detach()).abs().max().item()) for k in ag_aux}

    max_1b_err = max(errs_1b.values())
    max_all_err = max(max_1b_err, max(errs_aux.values()))
    assert y_err < 1e-13 and max_all_err < 1e-13, (
        f"Theorem R30-1B FP64 mismatch: y={y_err}, max={max_all_err}, errs={errs_1b}"
    )
    return {
        "pdb_scaffold": pdb_code,
        "shape_tested": f"d_out={d_head} x d_in={d_in} (anchor k_L={k_L} x k_R={k_R}, pocket r_a={r_a})",
        "pdb_green_meta": {"left": meta_L, "right": meta_R},
        "forward_y_max_abs_err_fp64": y_err,
        "max_chembio_allosteric_param_grad_abs_err_fp64": max_1b_err,
        "max_all_param_grad_abs_err_fp64": max_all_err,
        "per_chembio_allosteric_param_max_abs_err_fp64": errs_1b,
        "per_aux_param_max_abs_err_fp64": errs_aux,
    }


def main():
    t0_all = time.perf_counter()
    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    dev_name = t.cuda.get_device_name(0) if device.type == "cuda" else f"Local_CPU_PyTorch_{t.__version__}"
    print(f"[R30 FP64 VERIFY START] device={device} ({dev_name})", flush=True)

    pdb_audit = verify_real_pdb_vs_flat1d_structural_audit_fp64(device=device)
    u64 = pdb_audit["real_1UBQ_d64_k16"]
    a214 = pdb_audit["real_4AKE_native214_k54"]
    a1024 = pdb_audit["real_4AKE_C5_oligomer_d1024_k128"]
    print(
        f"[REAL PDB 3D FOLD AUDIT] 1UBQ(d=64): lr_contacts={u64['long_range_tertiary_contacts_sep_ge_4']} "
        f"(vs 1D=0), lambda2={u64['lambda2_kirchhoff_binary_fp64']:.6f} ({u64['spectral_gap_ratio_binary_vs_1d_x']}x vs 1D), "
        f"cond(G)={u64['stabilized_green_cond']} | "
        f"4AKE(N=214): lr_contacts={a214['long_range_tertiary_contacts_sep_ge_4']}, "
        f"lambda2_ratio={a214['spectral_gap_ratio_binary_vs_1d_x']}x | "
        f"4AKE_C5(d=1024,k=128): lr_contacts={a1024['long_range_tertiary_contacts_sep_ge_4']}, "
        f"mean_deg={a1024['mean_3d_contact_degree']}, cond(G)={a1024['stabilized_green_cond']}",
        flush=True,
    )

    rank_audit = verify_equal_param_chembio_rank_audit_fp64(device=device)
    print(
        f"[EQUAL ~8x BUDGET RANK AUDIT (64x64)] "
        f"Physics_R29-1A(513p): erank={rank_audit['Physics_R29_1A_ScreenedGravity_513p']['erank_fp64']} -> "
        f"Chem_R30-1A(515p): rank={rank_audit['Chem_R30_1A_MorsePauli_Homeo_515p']['matrix_rank_fp64']}, "
        f"erank={rank_audit['Chem_R30_1A_MorsePauli_Homeo_515p']['erank_fp64']} | "
        f"ChemBio_R30-1B({rank_audit['ChemBio_R30_1B_RealPDB_1UBQ_Fold_HBond_Allosteric_MWC_512p']['num_params']}p <= 512p): "
        f"rank={rank_audit['ChemBio_R30_1B_RealPDB_1UBQ_Fold_HBond_Allosteric_MWC_512p']['matrix_rank_fp64']}, "
        f"erank={rank_audit['ChemBio_R30_1B_RealPDB_1UBQ_Fold_HBond_Allosteric_MWC_512p']['erank_fp64']}",
        flush=True,
    )

    r30_1a_coupled = verify_theorem_r30_1a_forward_rtrl_fp64(device=device, coupled_clock=True, use_subtractive_adapter=True)
    r30_1a_decoupled = verify_theorem_r30_1a_forward_rtrl_fp64(device=device, coupled_clock=False, use_subtractive_adapter=False)
    print(
        f"[THEOREM R30-1A (CHEM MORSE-PAULI + TURRIGIANO HOMEO) FP64 EXACT] "
        f"Coupled max_err = {r30_1a_coupled['max_chem_homeo_param_grad_abs_err_fp64']:.3e} | "
        f"Decoupled max_err = {r30_1a_decoupled['max_chem_homeo_param_grad_abs_err_fp64']:.3e}",
        flush=True,
    )

    r30_1b_sq = verify_theorem_r30_1b_pdb_allosteric_rtrl_fp64(device=device, d_in=24, pdb_code="1UBQ", r_a=2)
    r30_1b_tall = verify_theorem_r30_1b_pdb_allosteric_rtrl_fp64(device=device, d_in=17, pdb_code="1UBQ", r_a=1)
    r30_1b_wide = verify_theorem_r30_1b_pdb_allosteric_rtrl_fp64(device=device, d_in=23, pdb_code="4AKE", r_a=2)
    print(
        f"[THEOREM R30-1B (REAL PDB FOLD + i+4 PITCH + ALLOSTERIC MWC) FP64 EXACT] "
        f"Square(24x24, 1UBQ, r_a=2) max_err = {r30_1b_sq['max_chembio_allosteric_param_grad_abs_err_fp64']:.3e} | "
        f"Rect-Tall(24x17, 1UBQ, r_a=1) max_err = {r30_1b_tall['max_chembio_allosteric_param_grad_abs_err_fp64']:.3e} | "
        f"Rect-Wide(16x23, 4AKE, r_a=2) max_err = {r30_1b_wide['max_chembio_allosteric_param_grad_abs_err_fp64']:.3e}",
        flush=True,
    )

    max_1a = max(
        r30_1a_coupled["max_all_param_grad_abs_err_fp64"],
        r30_1a_decoupled["max_all_param_grad_abs_err_fp64"],
    )
    max_1b = max(
        r30_1b_sq["max_all_param_grad_abs_err_fp64"],
        r30_1b_tall["max_all_param_grad_abs_err_fp64"],
        r30_1b_wide["max_all_param_grad_abs_err_fp64"],
    )
    overall_max_err = max(max_1a, max_1b)
    assert overall_max_err < 1e-13, f"FP64 oracle gate failed: {overall_max_err}"

    elapsed_s = round(time.perf_counter() - t0_all, 3)
    out = {
        "round": "R30_Camp9_Step1_ChemBio_Allosteric_FP64_Proofs",
        "device": dev_name,
        "elapsed_sec": elapsed_s,
        "zero_autograd_in_rtrl_enforced": True,
        "overall_max_rtrl_vs_autograd_bptt_abs_err_fp64": overall_max_err,
        "theorem_r30_1a_max_abs_err_fp64": max_1a,
        "theorem_r30_1b_max_abs_err_fp64": max_1b,
        "all_fp64_gates_passed_lt_1e13": True,
        "real_pdb_3d_fold_vs_flat1d_structural_audit_fp64": pdb_audit,
        "equal_budget_8x_rank_and_erank_audit_fp64": rank_audit,
        "theorem_r30_1a_chem_morse_pauli_homeo_forward_rtrl_fp64": {
            "coupled_complex_with_subtractive_adapter": r30_1a_coupled,
            "decoupled_complex_raw_input": r30_1a_decoupled,
        },
        "theorem_r30_1b_real_pdb_fold_hbond_allosteric_mwc_rtrl_fp64": {
            "square_24x24_1UBQ_ra2": r30_1b_sq,
            "rectangular_tall_24x17_1UBQ_ra1": r30_1b_tall,
            "rectangular_wide_16x23_4AKE_ra2": r30_1b_wide,
        },
    }

    out_path = HERE / "verify_r30_chembio_allosteric_rtrl_fp64.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(
        f"=== [R30 STEP-1 FP64 PROOFS ALL PASSED < 1e-13 | max_1a={max_1a:.3e}, max_1b={max_1b:.3e}, "
        f"overall={overall_max_err:.3e} in {elapsed_s}s] Saved to {out_path} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
