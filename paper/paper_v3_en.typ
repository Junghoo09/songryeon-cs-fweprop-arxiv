#set page(
  paper: "us-letter",
  margin: (top: 19mm, bottom: 19mm, left: 20mm, right: 20mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.3pt, fill: rgb("#555555"), style: "italic")
      Dual-O(1) Complex Fast-Weight RTRL, Iso-Norm Homeostatic Surprise, and 3D Protein-Folded Anchor Tension (v3.7 Preprint)
      #h(1fr)
      J. Huh (2026)
      #v(2pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#CCCCCC"))
    ]
  },
  footer: context [
    #set text(size: 8.8pt, fill: rgb("#444444"))
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
    #h(1fr)
  ]
)

#set text(font: ("Times New Roman", "Georgia", "Liberation Serif"), size: 9.6pt, fill: rgb("#111111"), lang: "en")
#set par(leading: 0.55em, justify: true)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(7pt)
  text(size: 11.4pt, weight: "bold")[#it]
  v(2.5pt)
}
#show heading.where(level: 2): it => {
  v(4.5pt)
  text(size: 10.1pt, weight: "bold")[#it]
  v(1.8pt)
}
#show table.cell: set par(justify: false)

#let thm_box(title, body) = block(
  width: 100%,
  fill: rgb("#F7F8FA"),
  stroke: (left: 2.4pt + rgb("#0F5132"), top: 0.4pt + rgb("#D6DBE0"), right: 0.4pt + rgb("#D6DBE0"), bottom: 0.4pt + rgb("#D6DBE0")),
  inset: (x: 9pt, y: 7pt),
  radius: 2pt,
)[
  *#title.* #emph[#body]
]

#let r27fp = json("/results/results_round27_event_clocked_rtrl_fp64.json")
#let r27a = json("/results/results_round27_extreme_horizon_credit_arena.json")
#let r27b = json("/results/results_round27_93m_b1_kernel_fusion.json")
#let fmt_cell(d) = [#str(d.mean_acc_pct)% #text(size: 7.5pt, fill: rgb("#555555"))[±#str(d.std_acc_pct)]]

#align(center)[
  #line(length: 100%, stroke: 1.4pt + black)
  #v(6pt)
  #text(size: 14.4pt, weight: "bold")[
    Global-Tape-Free Dual-$O(1)$ Complex Fast-Weight Forward RTRL and Radius-1 Cortical Stencils:\
    All-Layer Coherent & Quantum-Zeno Dual-Sketched Key RTRL, Zero-Threshold Iso-Norm Homeostatic Surprise (`99.44%`), 3D Elastic Green-Anchor Tension, and Real Protein-Folded (`1UBQ/4AKE`) Continual Learning up to `2.70B`
  ]
  #v(6pt)
  #line(length: 100%, stroke: 0.6pt + black)
  #v(6pt)
  #text(size: 10.6pt, weight: "bold")[Junghoo Huh] #super[1] \
  #v(1.5pt)
  #text(size: 8.9pt, fill: rgb("#333333"))[
    #super[1] Independent Researcher (SongRyeon Continuity Intelligence Project) \
    Concept DOI: `10.5281/zenodo.25549123` · Repository: `https://github.com/Junghoo09/songryeon-cs-fweprop-arxiv` \
    Unified Preprint Version 3.7 (Consolidating Rounds 21–31) — December 31, 2026
  ]
]

#v(6pt)

#block(
  width: 100%,
  inset: (x: 14pt, y: 8pt),
  fill: rgb("#FAFAFA"),
  stroke: 0.5pt + rgb("#DDDDDD"),
)[
  #align(center)[#text(weight: "bold", size: 9.5pt)[Abstract]]
  #v(2.5pt)
  #set text(size: 8.9pt)
  Can a deep recurrent neural network learn continuously as a single resident organism (`B = 1`) under strictly bounded $O(1)$ temporal and spatial activation memory, *zero* raw-history replay, and `0%` reverse-mode automatic differentiation (`Autograd`)—and under what exact mathematical and physical conditions does it outperform or underperform modern Backpropagation (`Stateful TBPTT`, `Activation Checkpointing BPTT`, `Mixed-Precision BP`, `Reversible RNNs`), exact linear-SSM RTRL (`Online LRU`), and selective 1D SSMs? Consolidating Rounds 21–31 of the SongRyeon project, we report seven falsifiable results:
  *(1) Scaling & Unconfounded Depth Decomposition (`R21–R25`):* Combining one-way complex phase diodes ($Pi_phi (z) = "Re"(e^(-i phi) dot.o z)$), 4-tile Wirtinger WY chunk representations, window-fused associative forward RTRL (`Theorem R25-1`, `3.61x` speedup, FP64 error $7.11 times 10^(-15)$), and a depth-$O(1)$ Radius-1 nearest-neighbor cortical stencil (`<= 2` live cached layers, `>= 2`-hop leakage `== 0.0`), zero-autograd models follow a clean power law from `1.73M` to `106.76M` parameters ($R^2 = 0.993$) and complete the `90,000,000`-byte Hutter Prize `enwik8` marathon at `92.98M` (`8.24 GiB` byte-constant VRAM vs. `19.58 GiB` OOM for `TBPTT-256`), reaching `1.5322` Frozen / **`1.4507 BPB`** Prequential Online. Crucially, an adversarial reviewer control (`Control B: Stateful TBPTT-96`, `carry_state = True`, `23.42M`, `1.4563 / 1.3642 BPB`) reveals that state carry aided our earlier win over stateless `BP-96` (`1.6501 / 1.5473`), while under strict `carry_state = True` parity, `1-Hop` stencils close **`53.4%` (`23.4M`) to `76.4%` (`93.0M`)** of the pure `0-Hop` $->$ `8-Hop` global depth-backprop gap without global depth tapes.
  *(2) Exact Non-Commutative Key, Per-Feature Gate, and Event-Clocked Complex WY Forward RTRL (`Theorems R26-1, R26-2, R27-1`):* We extend closed-form `O(1)` cross-window forward RTRL from values (`Wv`) to normalized Householder keys (`Wk`), complex phase gates (`Wphs`), per-feature write gates (`Wbeta`), and data-dependent event-clocked retention $lambda_t = exp((-kappa_h + i omega_h) beta_t)$ (`FP64` error $4.88 times 10^(-15)$ with `+0` extra parameters), raising 16,384-step causal gradient survival from `0.28%` (passive decay) to **`55.81%`** (`198x`).
  *(3) Extreme-Horizon Unsegmented Delayed Credit (`Delta = 256 .. 65,536`, `0` Replay):* On bottlenecked on-event nuisance tasks where mere retrieval (`Frozen-Write TTT`, `17.4–41.8%` in Regime I) and `Stateful TBPTT-64` (`16.7–21.7%` in Regime I) fail, Event-Clocked `SongRyeon R27` breaks Camp 5's passive-decay wall through `Delta = 16,384` (`256x` beyond `W = 64`), lifting `Delta = 16,384` accuracy from `14.14 ± 4.87%` (`R26 Passive`) to **`82.32 ± 8.87%`** (`R27-Exact`, `502.4 MiB`) and **`63.13 ± 24.16%`** (`R27-Sk4`, `339.9 MiB`), while showing a modest above-chance lift at `Delta = 65,536` (`22.22 ± 4.81%`, `Selective 1D SSM` `27.08 ± 9.55%` vs. `12.5%` chance under `~2.7` causal delay cycles) and separating sharply from 1D `Online LRU` and `Selective 1D SSM RTRL` (`Theorem R27-2`) on 6-entity unknown-subspace associative overwrite (`Regime II`: **`98.69%` vs. `11.86%`** at `Delta = 1,024`; **`65.69%` vs. `13.87%`** at `Delta = 4,096`).
  *(4) `B = 1` Resident Organism Cost, CUDA-Graph Kernel Fusion & Scale Ladder (`R26A & R27B`):* With sign-magnitude IEEE-754 Stochastic-Rounding `BF16` master weights and 1-state `BF16 Lion`, `B = 1` online learning fits **`637.9M` parameters in `4 GiB`** and **`2.705B` in `16 GiB`** (`L = 8,192 .. infinity`, `4.2x–6.9x` larger than `Checkpointing BPTT`). Fusing projections, removing redundant backward passes, and capturing `torch.cuda.CUDAGraph` accelerates `93.0M B = 1` online training (`R27 Fused Mk`, `Zv + Mk`) **`~13.8x`** (`4.91` $->$ **`~0.355 ms/tok`**, **`~2,815 tok/s`**, `285.2` $->$ **`~51.7 mJ/tok`**, `674 MiB`; `EventGate-Sk4` with `Theorem R27-1` across all 8 layers: **`~0.40 ms/tok`**, `890 MiB`)—putting `Fused Mk` within `~20%` of optimizer-matched `TBPTT-64` (`0.29 ms/tok`, `44.1 mJ/tok`, `829 MiB`, blind `> 64` steps) and **`10x` faster** than optimizer-matched `Checkpointing BPTT` (`3.59 ms/tok`, `4,872 MiB` at `L = 65,536`).
  *(5) Mimicry vs. Functional Will (`R26C`):* Under 16-turn online updates, reaction imitation saturates at `0.924` cosine with `0.0%` myopic-trap override (`45.5%` project success), whereas `R26` delayed-outcome RTRL reaches **`95.09 ± 6.07%`** (`92.1%` override) after `6,400` continual turns (honestly trailing imitation during `1,152`-turn cold-start exploration, `29.2%` vs `40.1%`).
  *(6) All-Layer Dual-Sketched Key RTRL, `16,384`-Step Overwrite Phase Transition, and Physics-to-Biology 3D Folded Anchor Manifolds (`R28–R30`):* Pre-contracting output sketches through the key normalization Jacobian (`Theorem R28-1`, FP64 error $7.55 times 10^(-15)$) activates non-commutative Key RTRL across *all 8 layers* of `93.0M B = 1` in **`1,058.0 MiB` (`3.79x` smaller and `1.88x` faster at `2,259.6 tok/s` than top-2-layer `R27`, `3.4372 BPB`)**, while a gate-separated subtractive adapter (`Theorem R28-2`) avoids linear Oja's `63.4%` nuisance trap and resolves 6-entity `Delta = 16,384` overwrite at `13.75x Delta` delay cycles (**`97.81 ± 3.79%`**, `2x2` main effect `+38.89%p`, vs. `22.05%` for equal-state `1D SSM`; honestly reporting our pre-registered `tw = 1,650` miss at `19.19%`). Parameterizing projections via 3D physical elastic Green's tension (`Theorem R29-1B`, FP64 error $5.33 times 10^(-15)$), chemical Morse-Pauli steric orbitals (`Theorem R30-1A`), and real experimental PDB `C_alpha` Kirchhoff folds (`1UBQ` & `4AKE` Adenylate Kinase + alpha-helix `i+4` H-bond ridges + allosteric `MWC` gating, `Theorem R30-1B`) preserves `100%` full rank at `8x–54x` compression—beating equal-budget `Flat LoRA` by `-0.1425` to `-0.1630 BPB` on 4-layer `enwik8`, shrinking `93M B = 1` online VRAM to **`735.4–757.4 MiB`** (`62.9–64.3 mJ/tok`), and reaching an all-time `93M B = 1` record **`3.4055 BPB` (`4AKE` 3D fold, `2,382 tok/s`)** ahead of full dense `93M` (`3.4492 BPB`).
  *(7) Zero-Threshold Iso-Norm Homeostatic Surprise, Quantum-Zeno vs. Coherent Stiefel Sketching, and Pin-Dominant Michaelis-Menten Folds (`R31`):* Attacking v3.6's three disclosed failure boundaries under pre-registered gates (`1 HIT / 2 PARTIAL HIT / 1 MISS`), *(a)* a strict `t-1` causal precision-surprise + Turrigiano target-sparsity gate (`Theorem R31-2`, `0` hardcoded thresholds, `0.0`-bit future leakage, FP64 error $1.42 times 10^(-14)$) achieves `AUROC = 1.0000` on an adversarial **Iso-Norm (`||x_t||_2 === 3.0`)** 6-entity stream where `R28`'s hardcoded `relu(||x||-2.6)` collapses to `11.99%`, driving `SongRyeon R31-2` to **`99.44 ± 0.64%`** at `Delta = 4,096` (`880` steps, vs. `11.71%` `1D SSM`, `13.38%` `TBPTT-64`, and `21.21%` `Frozen TTT` given the identical gate; honestly noting `45.23%` at `Delta = 1,024`, `220` steps); *(b)* adiabatic Quantum-Zeno Stiefel parallel transport (`Theorem R31-1`, FP64 error $5.55 times 10^(-15)$, `95.01%` 256-window survival vs. $1.78 times 10^(-46)$ naive I.I.D.) rescues `16,384`-step `4x4` sketching (`271.5 MiB`) from `17.17%` (`I.I.D.`) and `20.37%` (`R28`) to `47.30%` (missing our `81.0%` prediction), while an unconfounded **batch-coherent stationary Stiefel control (`VarCalib=False`)** jumps to **`68.52 ± 14.60%`**, exposing moving-subspace drift; and *(c)* `324`-pin `(0,+4)` `1UBQ/4AKE` folds with smooth diagonal Michaelis-Menten saturation (`Theorem R31-3`, FP64 error $4.22 times 10^(-15)$) overtake `1D Physics` and `Shuffled-PDB` (`3/3` seeds) at `d = 64, Delta = 2,048` (**`63.37%`** vs. `50.45% / 48.23%`) and restore `93M B = 1` speed **`+20.4%`** over `MWC` (**`2,254.5 tok/s`, `761.25 MiB`**, paired `seed = 11` #1 **`3.4232 BPB`**).
]

= Problem Statement, Scope Clarification, and Prior Art

Modern backpropagation-through-time (BPTT) paired with mixed precision and activation checkpointing (Chen et al., 2016) is formidable on offline batch-parallel GPUs. Earlier claims in local-learning literature—such as assuming spatial backpropagation is physically impossible on optical or analog chips—have been refuted by in-situ photonic backpropagation and forward-forward demonstrations (Pai et al., 2023; Xue et al., 2024). To evaluate whether a tape-free continual learning architecture has a *structural reason to exist*, we adopt strict **terminological precision** and an adversarial **`Player != Referee`** protocol:

1. **`0% Autograd` vs. Analytical Local Adjoints:** Every SongRyeon engine runs with `torch.set_grad_enabled(False)` and `0` calls to `.backward()` or `autograd.grad` (verified via static AST audits). In `Track 1` (digital GPU/NPU engines `R24–R27`), analytical intra-chunk Wirtinger WY adjoints ($T_("inv")^H$) and Radius-1 block Jacobians ($W_2^top, W_1^top, W_o^top$) *are* computed within the active `64`-token tile and `<= 2` active layers, eliminating **global temporal tapes ($O(1)$ in $L$)** and **global depth tapes ($O(1)$ in $D$, `>= 2`-hop gradient `== 0.0`)**, NOT local intra-block transpose multiplications. Weight-transport-free 2-phase Sylvester-Bregman predictive coding (`Track 2`, v2) is reserved for mixed-signal hardware where $W^top$ is physically unavailable.
2. **Comparison Against Strongest Prior Art:** Prior online RTRL language models operated at `0.13M–1.31M` parameters—e.g., `KF-RTRL` (Mujika et al., 2018), `OK-RTRL` (`133K` params; Benzing et al., 2019), and `tPC-RTRL` (`1.31M` params, 2026). Linear diagonal SSMs such as `Online LRU` (Zucchet et al., 2023; Orvieto et al., 2023) achieve exact linear-time RTRL by restricting state dynamics to 1D elementwise complex recurrences $h_t = lambda dot.o h_(t-1) + B u_t$, sacrificing 2D data-dependent Householder key erasure $(I - beta_t k_t k_t^H)$ (Schlag et al., 2021; Yang et al., 2025). Reversible architectures (MacKay et al., 2018) reconstruct past states without activation storage only under conservative ($gamma = 1$) dynamics; under dissipative forgetting ($gamma = 0.98$), reverse-iteration FP32 numerical drift explodes exponentially as $gamma^(-L)$ (reaching $7.01 times 10^7$ by $L = 1,024$).

= Mathematical Foundations (`FP64`-Verified, `0%` Autograd)

Consider a layer with $H$ fast-weight heads ($H/2$ real, $H/2$ complex), head dimension $d_k = d / H$, unit-normalized keys $k_t in CC^(d_k)$ rotated by an input-dependent phase diode $rho_t = e^(i phi_t)$ ($phi_t in (-4 pi/9, 4 pi/9)$), values $v_t = W_v x_t$, write gates $beta_t = sigma(W_beta x_t + b_beta) in (0, 1)$, and readout diode $o_t = "Re"(e^(-i phi_t^("out")) dot.o (S_t q_t))$ (`dim ker = d > 0`).

#thm_box("Theorem 1 (Window-Fused Associative Value, Key, and Per-Feature Gate Forward RTRL — R23/R25/R26)")[
  Partition a window of length $W = n_c C$ into $C = 64$ WY tiles with unitriangular inverse $T_("inv") = (I_C + L_("strict") dot.o (beta bold(1)^top) dot.o (K K^H))^(-1)$ and effective write kernel $W_("eff") = T_("inv")^top (Lambda_("end") dot.o beta dot.o overline(K)) in CC^(C times d_k)$. Let $A_c = Lambda_C I_(d_k) - (Lambda_("pow1") dot.o K_c)^top W_("eff", c)$ be the exact tile right-propagator and $A_("after", c) = product_(c' > c) A_(c')$. Then:
  *(i) Exact Value Factorization (`R23-1 & R25-1`):* $S_t = W_v Z_t$ holds across arbitrary multi-tile windows, advancing $Z in CC^(d times d_k)$ via one window-wide real Tensor-Core `bmm` (`FP64` error $1.34 times 10^(-15)$, `3.61x` faster than per-tile complex `cgemm`).
  *(ii) Sketched & Exact Non-Commutative Key/Phase RTRL (`R26-1`):* For Hadamard sketch $U_("sk") in RR^(m times d_k)$ ($EE[U_("sk")^top U_("sk")] = I_(d_k)$, exact at $m = d_k$), cross-window sensitivities $E_k = U_("sk") (partial S / partial W_k)$ and $E_("phs") = U_("sk") (partial S / partial W_("phs"))$ advance with *zero* extra triangular solves (`FP64` max error $1.11 times 10^(-15)$ and $9.99 times 10^(-16)$; $m = 4$ 256-draw cosine `0.9985`).
  *(iii) Per-Feature Gate Outer-Product RTRL (`R26-2`):* Whereas rank-1 decoupled-mean traces ($E_beta times.o X_beta$) collapse to cosine `-0.0189` under sparse triggers in noise, the closed-form right-vector $q_(beta, c) = Lambda_("end") dot.o overline(K_c) - (L_("strict") dot.o K_c K_c^H)^top W_("eff", c)$ yields exact cross-window $partial cal(L) / partial W_beta$ (`FP64` error $5.00 times 10^(-16)$).
]

#thm_box("Theorem 2 (Radius-1 Depth-O(1) Cortical Stencil & Event-Clocked Complex WY RTRL — R24 & R27-1)")[
  *(i) Strict Radius-1 Spatial Locality (`R24-1..3`):* Pulling layer $ell + 1$'s direct 0-hop readout residual $g_(ell+1)^("dir")$ back exactly *one* block ($J_("block", ell+1)^top g_(ell+1)^("dir")$) before layers $ell + 2 dots D - 1$ execute forward recovers $"ker"(E_("out"))$ induction features (`FP64` FD error $1.59 times 10^(-9)$), holds live activation caches at **`<= 2` layers** for arbitrary depth $D$, and guarantees identically **`0.0`** perturbation leakage from any layer $|ell' - ell| >= 2$.
  *(ii) Event-Clocked Complex WY Recurrence & Exact Forward RTRL (`R27-1`, `+0` Extra Parameters):* Replace wall-clock passive decay ($lambda_h = "const"$, which attenuates 16,384-step traces by $|lambda|^(16384) approx 0.0039$) with data-dependent event-clocked complex retention:
  $ S_t = lambda_t S_(t-1) (I - beta_t k_t overline(k)_t^top) + beta_t v_t overline(k)_t^top, quad lambda_t = exp(nu_h eta_t), quad nu_h = -kappa_h + i omega_h in CC quad (kappa_h >= 0), $
  with either coupled event clocking ($eta_t equiv beta_t$, `+0` extra parameters) or decoupled selective retention ($eta_t = sigma(W_eta x_t + b_eta)$). Using intra-tile prefix log-sums $g_t = sum_(r=0)^t nu_h eta_r$, the pairwise decay matrices $L_("causal")[t, s] = bold(1)_(t >= s) exp(g_t - g_s)$ remain bounded ($<= 1$) and preserve $O(C)$ WY triangular inversion. Intra-tile clock adjoints reduce to an $O(C)$ reverse prefix sum $partial cal(L) / partial eta_r = "Re"(nu_h sum_(t=r)^(C-1) c_g [t])$, while cross-window forward RTRL adds the closed-form clock injection $Omega_(eta, t) = eta_t (1 - eta_t) nu_h (P_t - beta_t (P_t k_t) overline(k)_t^top) A_(t -> "win")$ into the existing $(m times d_("in") times d_k)$ gate trace (`0` extra state bytes in coupled mode; verified in `FP64` against `100%`-Autograd BPTT to *#raw(str(calc.round(r27fp.theorem_r27_1_event_clocked_complex_wy_rtrl.coupled_complex_0_extra_params.max_grad_abs_err_fp64 * 1e15, digits: 2)) + "e-15")*). As $beta_t -> 0$ during quiescent intervals, $lambda_t -> 1$ and $A_c -> I_(d_k)$, lifting 16,384-step $t = 0$ causal RTRL impulse survival from `0.0000%` (`R26` $b_beta = -2$) and `0.282%` (`R26` $b_beta = -8$) to **`55.81%`** (`197.9x` gain).
]

= `90MB enwik8` Continual Scaling & Unconfounded `Control B` Decomposition (`R22–R25`)

Across 4 model scales (`1.73M` $->$ `106.76M`, `12` layers) on `2.62M` `enwik8` bytes (`R22`), `0%`-Autograd SongRyeon follows a monotonic power law ($alpha = 0.0207$, $R^2 = 0.9930$; assumption-free floor-0 $R^2 = 0.9937$), whereas Direct Feedback Alignment collapses ($R^2 = 0.2357$). On the locked `L = 836` unhinted overloaded recall referee (`round9_why_locked.py`, 5 seeds, `1,920` episodes, `R23A`), exact unsketched `O(1)` forward RTRL achieves **`95.52 ± 1.15%`** (`99.04%` overwrite), defeating `Stateful TBPTT-64` (`65.83 ± 5.55%`, `+29.69%p`) and `Full BPTT` (`82.55 ± 2.72%`) at byte-constant `62.80 MB` memory.

On the full single-pass **`90,000,000`-byte Hutter Prize `enwik8` marathon** (`89,985,024` train bytes; `4,976,640` held-out official `raw[95M:100M]` test bytes, `B = 48`), we executed a complete **6-arm causal matrix** (`Table 1`) including an adversarial reviewer control (**`Control B: Stateful TBPTT-96`**, `carry_state = True`):

#table(
  columns: (26%, 9%, 10%, 14%, 13%, 9%, 9%, 10%),
  inset: 4.5pt,
  align: (left, right, center, center, right, right, right, right),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 3 or row == 4 { rgb("#EEF6F0") } else if row == 5 { rgb("#FFF8E7") } else { white },
  table.header(
    [*Arm (`89.99M` Train $->$ `4.98M` Test B)*], [*Params*], [*$W$ / Carry*], [*Depth / Autograd*], [*Peak VRAM*], [*Time*], [*Frozen*], [*Online BPB*],
  ),
  [`SongRyeon R23` (Stagewise 0-Hop)], [`23.42M`], [`256 / True`], [`0-Hop O(1) / 0%`], [`3,868.8 MiB`], [`42.1m`], [`1.8140`], [`1.7311`],
  [`Control A: Stateless BP-96`], [`23.42M`], [`96 / False`], [`8-Hop O(D) / 100%`], [`4,283.7 MiB`], [`57.1m`], [`1.6501`], [`1.5473`],
  [*`SongRyeon R24` (Radius-1 Stencil)*], [`23.42M`], [`256 / True`], [*`1-Hop O(1) / 0%`*], [`4,293.9 MiB`], [`52.1m`], [*`1.6215`*], [*`1.5352`*],
  [*`SongRyeon R25` (Fused Dual-O(1))*], [*`92.98M`*], [`256 / True`], [*`1-Hop O(1) / 0%`*], [*`8,441.3 MiB`*], [`85.9m`], [*`1.5322`*], [*`1.4507`*],
  [`Control B: Stateful TBPTT-96`], [`23.42M`], [`96 / True`], [`8-Hop O(D) / 100%`], [`4,168.6 MiB`], [`55.2m`], [`1.4563`], [`1.3642`],
  [`Control D: Stateful TBPTT-256`], [`23.42M`], [`256 / True`], [`8-Hop O(D) / 100%`], [`11,258.1 MiB`], [`29.6m`], [`1.4265`], [`1.3600`],
)
#text(size: 8.2pt, fill: rgb("#444444"))[
  *Table 1:* Unconfounded 6-arm `90MB enwik8` causal matrix (`RTX 5080 16GB`). At `92.98M` (`B = 48, W = 256`), `100%`-Autograd `TBPTT-256` overflows physical VRAM (`19,577.9 MiB`), whereas `SongRyeon R25` runs in byte-constant `8,441.3 MiB` (`25.0%` less than `23.42M` `TBPTT-256`).
]

*Scientific Verdict from `Control B`:* Enabling `carry_state = True` in `BP-96` (`Control B`) improves Test BPB from `1.6501 / 1.5473` to `1.4563 / 1.3642`, transparently proving that state carry contributed to `R24`'s lead over stateless `Control A` and that on local-syntax-dominated Wikipedia text (`< 96` bytes), `8-Hop` spatial backprop outperforms `1-Hop` stencils at equal batch throughput. Simultaneously, holding `carry_state = True` constant across all stateful arms (`0` state-carry confound), upgrading `0-Hop R23` to `1-Hop R24` (`+0` parameters) closes **`53.8%` Frozen / `53.4%` Online** of the pure `8-Hop` depth-backprop gap, and scaling to `92.98M R25` inside `8.24 GiB` closes **`78.8%` Frozen / `76.4%` Online** without global depth or temporal tapes.

= Event-Clocked Delayed Credit Through `Delta = 16,384` and Failure Boundaries at `65,536` (`R26B & R27A`)

In Camp 5 (`R26B`, `W = 64` continuous unsegmented stream, `0` resets, `0` event-ID pointers, 5 seeds), `Theorems R26-1 & R26-2` solved unsegmented `Delta = 256` (`4x` window) delayed credit without replay—reaching **`99.93 ± 0.15%`** on selective gate integration (`Regime I`, vs. `13.97%` `R25`, `13.50%` `TBPTT-64`, `12.96%` `Online LRU`) and **`82.25 ± 23.28%`** on 6-entity associative overwrite (`Regime II`, `1.67x` faster than `Checkpointing BPTT`'s `85.18%`, whereas 1D `Online LRU` capped at **`39.93 ± 1.42%`** even at `Delta = 64` and `12.98%` at `Delta = 256` for lack of 2D key erasure). However, at `Delta >= 4,096`, *all* methods in Camp 5 collapsed to `~9–15%` chance due to passive spectral decay ($0.999662^(16384) = 0.0039$) and sample starvation (`1.3` delay cycles).

In Camp 6 (`R27A`), we test `Delta in {1024, 4096, 16384, 65536}` (`16x` to **`1,024x`** beyond the `W = 64` update window!) under a strict bottlenecked nonlinear write design $v_t = tanh(W_v x_t) in RR^(4 times 8)$ with simultaneous loud on-event orthogonal nuisance (`amplitude 3.6–4.2` vs. `1.85` signal) so mere state retrieval without updating $(W_k, W_v)$ across `Delta` steps fails (`verified by Frozen-Write TTT`!). Every competitor receives the identical instantaneous unsupervised local RMS-novelty scalar $s_t = "relu"(norm(x_t)_2 - 2.6)$ and matched quiescent leakage prior ($b_beta in [-10.5, -11.8]$), plus a fair `Mamba/GLA`-class **Selective 1D Complex SSM with exact `0%`-Autograd RTRL (`Theorem R27-2`, FP64 error $1.42 times 10^(-14)$)**:

#let r1 = r27a.regimes.regime1_bottleneck_integration
#let r2 = r27a.regimes.regime2_associative_overwrite
#table(
  columns: (24%, 7%, 8.5%, 8.5%, 8.5%, 8.5%, 8.5%, 8.5%, 8.5%, 9.5%),
  inset: 3.8pt,
  align: (left, center, right, right, right, right, right, right, right, right),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 6 or row == 7 { rgb("#EEF6F0") } else { white },
  table.header(
    [*Algorithm (`W=64`, 3 Seeds)*], [*Replay*],
    [*R-I 1K*], [*R-I 4K*], [*R-I 16K*], [*R-I 65K*],
    [*R-II 1K*], [*R-II 4K*], [*R-II 16K*], [*65K VRAM*],
  ),
  [`1. Frozen-Write TTT` (Retrieval)], [No],
    fmt_cell(r1.Delta_1024.Frozen_Write_EventClocked_TTT), fmt_cell(r1.Delta_4096.Frozen_Write_EventClocked_TTT),
    fmt_cell(r1.Delta_16384.Frozen_Write_EventClocked_TTT), fmt_cell(r1.Delta_65536.Frozen_Write_EventClocked_TTT),
    fmt_cell(r2.Delta_1024.Frozen_Write_EventClocked_TTT), fmt_cell(r2.Delta_4096.Frozen_Write_EventClocked_TTT),
    fmt_cell(r2.Delta_16384.Frozen_Write_EventClocked_TTT), [#str(r1.Delta_65536.Frozen_Write_EventClocked_TTT.peak_vram_mib) M],
  [`2. Stateful TBPTT-64` (EventClk)], [No],
    fmt_cell(r1.Delta_1024.Stateful_TBPTT64_EventClocked), fmt_cell(r1.Delta_4096.Stateful_TBPTT64_EventClocked),
    fmt_cell(r1.Delta_16384.Stateful_TBPTT64_EventClocked), fmt_cell(r1.Delta_65536.Stateful_TBPTT64_EventClocked),
    fmt_cell(r2.Delta_1024.Stateful_TBPTT64_EventClocked), fmt_cell(r2.Delta_4096.Stateful_TBPTT64_EventClocked),
    fmt_cell(r2.Delta_16384.Stateful_TBPTT64_EventClocked), [#str(r1.Delta_65536.Stateful_TBPTT64_EventClocked.peak_vram_mib) M],
  [`3. Online LRU` ($r_("max")=0.99999$)], [No],
    fmt_cell(r1.Delta_1024.Online_LRU_LongHorizon), fmt_cell(r1.Delta_4096.Online_LRU_LongHorizon),
    fmt_cell(r1.Delta_16384.Online_LRU_LongHorizon), fmt_cell(r1.Delta_65536.Online_LRU_LongHorizon),
    fmt_cell(r2.Delta_1024.Online_LRU_LongHorizon), fmt_cell(r2.Delta_4096.Online_LRU_LongHorizon),
    fmt_cell(r2.Delta_16384.Online_LRU_LongHorizon), [#str(r1.Delta_65536.Online_LRU_LongHorizon.peak_vram_mib) M],
  [`4. Selective 1D SSM RTRL` (R27-2)], [No],
    fmt_cell(r1.Delta_1024.Selective_1D_SSM_OnlineRTRL), fmt_cell(r1.Delta_4096.Selective_1D_SSM_OnlineRTRL),
    fmt_cell(r1.Delta_16384.Selective_1D_SSM_OnlineRTRL), fmt_cell(r1.Delta_65536.Selective_1D_SSM_OnlineRTRL),
    fmt_cell(r2.Delta_1024.Selective_1D_SSM_OnlineRTRL), fmt_cell(r2.Delta_4096.Selective_1D_SSM_OnlineRTRL),
    fmt_cell(r2.Delta_16384.Selective_1D_SSM_OnlineRTRL), [#str(r1.Delta_65536.Selective_1D_SSM_OnlineRTRL.peak_vram_mib) M],
  [`5. SongRyeon R26` (Passive Decay)], [No],
    fmt_cell(r1.Delta_1024.SongRyeon_R26_Passive_Decay), fmt_cell(r1.Delta_4096.SongRyeon_R26_Passive_Decay),
    fmt_cell(r1.Delta_16384.SongRyeon_R26_Passive_Decay), fmt_cell(r1.Delta_65536.SongRyeon_R26_Passive_Decay),
    fmt_cell(r2.Delta_1024.SongRyeon_R26_Passive_Decay), fmt_cell(r2.Delta_4096.SongRyeon_R26_Passive_Decay),
    fmt_cell(r2.Delta_16384.SongRyeon_R26_Passive_Decay), [#str(r1.Delta_65536.SongRyeon_R26_Passive_Decay.peak_vram_mib) M],
  [*`6. SongRyeon R27-Sk4`* (Event $m=4$)], [*No*],
    fmt_cell(r1.Delta_1024.SongRyeon_R27_EventClocked_Sk4), fmt_cell(r1.Delta_4096.SongRyeon_R27_EventClocked_Sk4),
    fmt_cell(r1.Delta_16384.SongRyeon_R27_EventClocked_Sk4), fmt_cell(r1.Delta_65536.SongRyeon_R27_EventClocked_Sk4),
    fmt_cell(r2.Delta_1024.SongRyeon_R27_EventClocked_Sk4), fmt_cell(r2.Delta_4096.SongRyeon_R27_EventClocked_Sk4),
    fmt_cell(r2.Delta_16384.SongRyeon_R27_EventClocked_Sk4), [*#str(r1.Delta_65536.SongRyeon_R27_EventClocked_Sk4.peak_vram_mib) M*],
  [*`7. SongRyeon R27-Exact`* (Event)], [*No*],
    fmt_cell(r1.Delta_1024.SongRyeon_R27_EventClocked_Ex), fmt_cell(r1.Delta_4096.SongRyeon_R27_EventClocked_Ex),
    fmt_cell(r1.Delta_16384.SongRyeon_R27_EventClocked_Ex), fmt_cell(r1.Delta_65536.SongRyeon_R27_EventClocked_Ex),
    fmt_cell(r2.Delta_1024.SongRyeon_R27_EventClocked_Ex), fmt_cell(r2.Delta_4096.SongRyeon_R27_EventClocked_Ex),
    fmt_cell(r2.Delta_16384.SongRyeon_R27_EventClocked_Ex), [*#str(r1.Delta_65536.SongRyeon_R27_EventClocked_Ex.peak_vram_mib) M*],
  [`8. Checkpointing BPTT` (Replay)], [Yes],
    fmt_cell(r1.Delta_1024.Checkpointing_BPTT_EventClock), fmt_cell(r1.Delta_4096.Checkpointing_BPTT_EventClock),
    fmt_cell(r1.Delta_16384.Checkpointing_BPTT_EventClock), fmt_cell(r1.Delta_65536.Checkpointing_BPTT_EventClock),
    fmt_cell(r2.Delta_1024.Checkpointing_BPTT_EventClock), fmt_cell(r2.Delta_4096.Checkpointing_BPTT_EventClock),
    fmt_cell(r2.Delta_16384.Checkpointing_BPTT_EventClock), [#str(r1.Delta_65536.Checkpointing_BPTT_EventClock.peak_vram_mib) M],
)
#text(size: 8.1pt, fill: rgb("#444444"))[
  *Table 2:* Unsegmented extreme-horizon delayed credit (`8`-way chance = `12.5%`; `R-II 65K` archived in JSON: all 7 no-replay arms score `8.51–11.72%` and replay `Checkpointing BPTT` scores `14.82%` due to 9-write multi-lane cold-start key collisions in $d_k = 8$, see Section 6). Online VRAM is measured purely on GPU (`1` live `64`-token window streamed from host RAM per step).
]

#figure(
  image("/assets/fig14_r27_extreme_horizon_1k_to_65k.png", width: 100%),
  caption: text(size: 8.3pt)[*(A)* `FP64` $t=0$ causal RTRL impulse survival across `16,384` steps (`R27`: `55.81%` vs `R26`: `0.28%`). *(B)* Regime I (`1,024..65,536` steps): Event-Clocked `R27-Exact` (`100.0%` at `4K`, **`82.32%`** at `16K`) breaks `R26 Passive`'s `16K` collapse (`14.14%`), before sample-budget attenuation at `65K` (`22.22%` `R27`, `27.08%` `Selective 1D SSM`). *(C)* Regime II (`6`-entity overwrite): 2D `SongRyeon R27-Exact` dominates 1D `Selective SSM` (`98.69%` vs `11.86%` at `1K`; `65.69%` vs `13.87%` at `4K`).]
)

= `B = 1` Resident Organism Scaling (`2.70B` in `16 GiB`), CUDA-Graph Fusion & Hardware Physics (`R26A, R26C & R27B`)

A single living continuity agent operates at **`B = 1`**, where weight, optimizer, and sensitivity memory cannot be amortized across batches. In `R26A`, combining sign-magnitude IEEE-754 Stochastic-Rounding `BF16` master weights, 1-state `BF16 Lion`, layer-immediate updates (`0.0 MiB` persistent grad dictionary), and `Zv + Eb + Mk` traces compressed `92.98M` (`B = 1, L = 8,192 .. 65,536`) online training to **`663.8 MiB` (`2.59x` `BF16` inference, `1.53x` `FP32` inference)**—enabling **`637.9M` online-trainable parameters inside a `4 GiB` edge budget** (`3,413.8 MiB`, vs. `93.0M` for `Checkpointing BPTT`) and **`2.705B` parameters inside `16 GiB` (`RTX 5080`)** (`13,464.8 MiB`, vs. `637.9M` for `Checkpointing BPTT` and `23.4M` for `Full BPTT`).

However, Camp 5 (`R26A`) honestly exposed two weaknesses: (i) Python eager-mode `B = 1` execution was `2.2x` slower (`4.91 ms/tok`, `285.2 mJ/tok`) than `Stateful TBPTT-64`, and (ii) Camp 5's `TBPTT-64` baseline used `FP32 + 2-state AdamW` (`1,839.5 MiB`), confounding optimizer slimming with tape elimination. In **`R27B` (`Table 3`, `Figure 2`)**, we (a) eliminate redundant per-layer FFN/WY backward passes and `t.cat` weight copies, (b) capture the entire 8-layer `93.0M` local-learning sweep in a single **`torch.cuda.CUDAGraph`**, (c) implant live `Theorem R27-1` Event-Clocked `m = 4` Hadamard Gate RTRL across all 8 layers, and (d) upgrade `Stateful TBPTT-64` and `Checkpointing BPTT` to the **identical `BF16-SR + 1-State BF16 Lion`** (`0` optimizer/precision confound):

#let m93 = r27b.modes_93m_b1_w64
#let ck93 = r27b.unconfounded_bf16sr_lion_checkpointing_bptt_horizon_scaling
#let c_mib(v) = raw(str(v) + " MiB")
#let c_ms(v) = raw(str(v) + " ms")
#let c_tps(v) = raw(str(v) + "/s")
#let c_mj(v, d) = raw(str(calc.round(v, digits: d)) + " mJ/t")
#table(
  columns: (32%, 11%, 11%, 12%, 12%, 11%, 11%),
  inset: 4.3pt,
  align: (left, right, right, right, right, right, center),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 3 or row == 4 { rgb("#EEF6F0") } else if row == 6 { rgb("#FFF8E7") } else { white },
  table.header(
    [*`92.98M` (`8L, d=1024, B=1, W=64`) Mode*], [*Alloc VRAM*], [*Latency*], [*Throughput*], [*NVML Gross*], [*L=65K VRAM*], [*Credit >64*],
  ),
  [`Infer BF16` (CUDAGraph, frozen)], c_mib(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").peak_vram_mib), c_ms(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").ms_per_tok), c_tps(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").tok_per_sec), c_mj(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").gross_mj_per_tok, 2), [`256.5 MiB`], [None],
  [`SongRyeon R26 UltraSlim` (Eager)], c_mib(m93.at("1_R26_UltraSlim_Eager_Baseline").peak_vram_mib), c_ms(m93.at("1_R26_UltraSlim_Eager_Baseline").ms_per_tok), c_tps(m93.at("1_R26_UltraSlim_Eager_Baseline").tok_per_sec), c_mj(m93.at("1_R26_UltraSlim_Eager_Baseline").gross_mj_per_tok, 1), [`663.9 MiB`], [`O(1)` Mk],
  [*`SongRyeon R27 Fused Mk` (Graph)*], [*#c_mib(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").peak_vram_mib)*], [*#c_ms(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").ms_per_tok)*], [*#c_tps(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").tok_per_sec)*], [*#c_mj(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").gross_mj_per_tok, 2)*], [*`674.0 MiB`*], [*`O(1)` Mk*],
  [*`SongRyeon R27 EventGate-Sk4` (Graph)*], [*#c_mib(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").peak_vram_mib)*], [*#c_ms(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").ms_per_tok)*], [*#c_tps(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").tok_per_sec)*], [*#c_mj(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").gross_mj_per_tok, 2)*], [*`889.8 MiB`*], [*`O(1)` R27-1*],
  [`SongRyeon R27 Event+Top2-Ek` (Graph)], c_mib(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").peak_vram_mib), c_ms(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").ms_per_tok), c_tps(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").tok_per_sec), c_mj(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").gross_mj_per_tok, 1), [`4,011.5 MiB`], [`O(1)` R27-1+Ek],
  [`Unconfounded TBPTT-64` (`BF16-Lion` Graph)], c_mib(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").peak_vram_mib), c_ms(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").ms_per_tok), c_tps(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").tok_per_sec), c_mj(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").gross_mj_per_tok, 2), [`829.3 MiB`], [*0% (Blind)*],
  [`Unconfounded Checkpointing` (`BF16-Lion`)], c_mib(ck93.L_64.peak_vram_mib), c_ms(ck93.L_65536.ms_per_tok), [`~280/s`], [`~200 mJ/t (est.)`], [*#c_mib(ck93.L_65536.peak_vram_mib)*], [`O(L)` Replay],
)
#text(size: 8.1pt, fill: rgb("#444444"))[
  *Table 3:* Hardware `40 Hz` NVML milliwatt audit on `RTX 5080` (`idle =` #raw(str(r27b.idle_watts) + " W"); all `W=64` modes directly NVML-metered, `Checkpointing` energy estimated from eager power). At `93M B=1`, cross-window `Wphs` traces (`Ephs`) are omitted (intra-window active): `R27 Fused Mk` tracks exact `Zv` + isotropic `Mk` (`734 MiB` graph pool); `R27 EventGate-Sk4` adds `Theorem R27-1` `m_g = 4` (`16x`-sketched) `EWb/Ebb` across all 8 layers + `Mk` (`964 MiB` pool); `Event+Top2-Ek` adds `m_k = 2` `Ek` on `L6..L7` (`4,802 MiB` pool); `Unconfounded TBPTT-64` uses `916 MiB` pool. Verified on 400-step `enwik8` online streaming (gain: #raw("+" + str(r27b.enwik8_b1_cudagraph_learning_verification.mk_fast.bpb_improvement)), #raw("+" + str(r27b.enwik8_b1_cudagraph_learning_verification.r27_event_gate_mk.bpb_improvement)), and #raw("+" + str(r27b.enwik8_b1_cudagraph_learning_verification.r27_event_sketched.bpb_improvement) + " BPB")).
]

#figure(
  image("/assets/fig15_r27_93m_b1_cudagraph_and_unconfounded_tbptt.png", width: 100%),
  caption: text(size: 8.3pt)[`93.0M` (`B = 1`) CUDA-Graph kernel fusion & optimizer-matched (`BF16-SR + 1-state Lion`) backprop audit: *(A)* `13.9x` throughput speedup (`206.9` $->$ `2,871.0 tok/s`), *(B)* `5.4x` NVML energy reduction (`276.0` $->$ `50.9 mJ/tok`), *(C)* `O(1)` horizon scaling vs. optimizer-matched `Checkpointing BPTT` (`674` vs. `4,872 MiB` at `L = 65,536`, `10.6x` faster).]
)

*Mimicry vs. Functional Will (`R26C-5B`) & Off-Chip DRAM Ledger (`R26C-3C`):* In a 5-seed procedural multi-project orchestration MDP (`update every 16 turns`, project horizon `24..48` turns, `35%` myopic traps), reaction imitation yields higher cosine when resetting recurrent state every 16 turns (`0.9243` vs. `0.9212` carry), yet both suffer `0.0%` trap override (`45.48%` project success). Training on delayed utility with `R26` forward RTRL starts lower during `1,152`-turn cold-start exploration (`29.24%` vs. `40.09%`), then reaches **`95.09 ± 6.07%`** (`92.09%` trap override) by `6,400` continual turns (`Outcome TBPTT-16`: `40.22 ± 2.53%`). On physical hardware (`93.0M, B = 1, L = 4,096`), `In-Situ Photonic FFM + Chunk-64 Checkpointing` (Xue et al., 2024) has lower short-horizon energy (`0.0208 mJ/tok`) than weight-stationary mixed-signal `Track 2` SongRyeon (`0.0751 mJ/tok`, `53.6 MiB` on-chip SRAM), *but requires unbounded $O(L)$ external history DRAM (`384 MB` at `4K` $->$ `6.1 GB` at `65K`)*, whereas `Track 1` & `Track 2` SongRyeon require **`0.0 MB` off-chip temporal history DRAM forever**.

= Dual-Sketched All-Layer Key RTRL, `16K` Overwrite Phase Transition, and 3D Physical-Chemical-Biological Weight Manifolds (`R28–R30`)

Camps 7–9 (`Rounds 28–30`) directly attack Section 5's `+3.1 GiB` key-RTRL bottleneck, the `Regime II Delta = 16,384` multi-entity overwrite wall, and the `O(d^2)` parameter/trace cost of dense projections under pre-registered adversarial predictions (`Player != Referee`, `<Gachi-Teullim>` discipline):

#thm_box("Theorem 3 (Unbiased Dual-Sketched Complex WY Key RTRL, Oja Spectral Trap, and 3D Folded Green-Anchor Forward RTRL — R28..R30)")[
  *(i) Dual-Sketched Key & Phase Forward RTRL (`R28-1`):* Given independent Hadamard-Rademacher sketches $U_L in RR^(m_L times d_k)$ and $U_A in RR^(m_A times d_k)$ ($EE[U_L^top U_L] = EE[U_A^top U_A] = I_(d_k)$), pre-contracting $w_(A,t)[r,b] = v_(A,t)[r,b] - (sum_(a') v_(A,t)[r,a'] u_(K,t)[a']) u_(K,t)[b]$ with $v_(A,t)[r,a] = U_A [r,a] (1 - t_(K,t,a)^2)/norm(t_(K,t))_2$ eliminates the 7D intermediate tensor (`FP64` discrepancy $1.01 times 10^(-16)$), yields unbiased $EE[hat(g)_(W_k)] = g_(W_k)^("exact")$, and matches `100%`-Autograd BPTT at full rank to $7.55 times 10^(-15)$.
  *(ii) Oja Nuisance Trap & Gate-Separated Subtractive Decorrelation (`R28-2`):* When transient on-event nuisance variance exceeds class variance ($lambda_("nuis") = 0.810 > lambda_("cls") = 0.451$), rank-8 linear Oja whitening captures `63.44%` nuisance and destroys `97.30%` of class signal (`9.77%` at `16K`). Annihilating the uncentered event burst mean ($norm(mu_("ev"))_2^2 = 14.11$) strictly on the content pathway preserves novelty gating while lifting 6-write Householder survival from `26.6%` $->$ `40.7%`.
  *(iii) 3D Elastic Green's Tension (`R29-1B`), Chemical Morse-Pauli Orbitals (`R30-1A`), and Real PDB Folded Kirchhoff Allostery (`R30-1B`):* Pure unanchored 3D pairwise gravity (`Gate-0`) incurs $O(d^4)$ cost (`335x` slower at $d=64$) and rank-1 collapse (`erank` $50.8 -> 1.000$). Conversely, polar-orthonormalized discrete Green's tension propagators $G_("PDB") = "orth"((I + tau L_("PDB"))^(-1) S^top) in RR^(d times k)$ from 1D meshes (`R29-1B`) or experimental protein $C_alpha$ Kirchhoff contact graphs (`1UBQ` `1.8 A`, `132` long-range contacts, `194.8x` spectral gap; `4AKE` Adenylate Kinase `2.2 A`, `910–4,310` contacts, `990x` spectral gap) paired with alpha-helix `0, +1, +4` hydrogen-bond ridges and optional Monod-Wyman-Changeux (`MWC`) substrate gating $alpha(x_t) = 1 + c_a tanh(U V^top x_t)$ preserve `100%` full matrix rank (`erank = 47.4–152.4` vs. `Flat LoRA` `3.9–7.3` at `8x` compression) and admit exact matrix-free `0%`-Autograd forward RTRL (`FP64` error $5.33 times 10^(-15)$; Morse-Pauli + Turrigiano row homeostasis `R30-1A`: $1.33 times 10^(-14)$).
]

*1. `R28` Empirical Verdict (`All-8-Layer Key RTRL` & `Delta = 16,384` `2x2` Phase Transition):* Activating `Theorem R28-1` (`m_L = 2, m_A = 4`) across **all 8 layers** of `93.0M B = 1` cuts VRAM **`3.79x`** (`4,011.5` $->$ **`1,058.0 MiB`**), speeds throughput **`1.88x`** (`1,200.7` $->$ **`2,259.6 tok/s`**, `78.07 mJ/tok`), and improves 400-step `enwik8` online adaptation to **`3.4372 BPB`**. On 6-entity `Regime II Delta = 16,384`, our pre-registered `tw = 1,650` (`6.45x Delta` cycles) point prediction (`71.0%`) **honestly failed at `19.19 ± 1.33%`** (replay `Checkpointing BPTT` stride-28 also stalled at `15.32%`). Matching `Delta = 4,096`'s exact `13.75x Delta` cycle budget (`tw = 3,520`, `0%` replay, `432.7 MiB`) triggered a sharp phase transition: a complete `2x2` factorial audit (`3` seeds) proves `Theorem R28-2` contributes a **`+38.89%p` pure main effect** (`Adapt OFF/WD 0.00 = 62.12 ± 33.57%`, `Adapt OFF/WD 0.04 = 50.67 ± 22.19%`, `Adapt ON/WD 0.00 = 92.76 ± 1.77%`, **`R28-Exact Adapt ON/WD 0.04 = 97.81 ± 3.79%`**), whereas equal-state `Selective 1D SSM RTRL` (`384` scalars, `2,418 MiB`) stalls at **`22.05 ± 4.58%`** (and frozen-row `DualSketch 4x4` caps at `18.01%` when $m_A = 4 < M_("ent") = 6$).

*2. `R29 & R30` Empirical Verdict (Physics $->$ Chemistry $->$ Structural Biology Scale Crossover):* Across 3 locked seeds on 4-layer `enwik8` (`1,600` steps, `8.02x` QKVO compression), `R29-1B` (`2.5973 ± 0.0459 BPB`, `erank = 131.6`) defeats equal-parameter `Flat LoRA` (`2.7398 BPB`, `erank = 4.6`) by **`-0.1425 BPB`** (`+0.0350 BPB` from `1.0x` `Full Dense` `2.5623`). Introducing chemical Pauli steric repulsion + Morse bond equilibrium + Turrigiano homeostasis (`R30-1A`) rescues 3D coordinate fields over monotonic gravity across `d = 64` (`21.20%` $->$ `30.99%`), `4L d = 256 enwik8` (`2.9260` $->$ `2.8523 BPB`), and `93M B = 1` (`3.5288` $->$ `3.4083 BPB`), while revealing a clean **Scale Crossover Law** for real PDB 3D protein folds (`Table 4`, `Figure 3`): under severe `512`-parameter pin starvation at `d = 64`, 1D `R29-1B` (`380` pins, `58.88%`) beats `1UBQ` `R30-6a/6c` (`320/64` pins, `42.44% / 34.65%`); at `d = 256` (`4L enwik8`, `600` steps), real `4AKE` folds overtake both `1D Physics` (`2.7902 / 2.7906` vs. `2.7936 BPB`), `Shuffled-PDB` (`2.8082 BPB`), and `Flat LoRA` (`2.9532 BPB`); and at **`d = 1024` (`93M B = 1` `CUDAGraph`)**, real `4AKE` 3D Kirchhoff folding (`k = 128`) achieves the **all-time best `3.4055 BPB`** at **`757.41 MiB`, `2,382.0 tok/s`, `62.94 mJ/tok`**, outperforming both `1D Physics` (`3.4351 BPB`, `752.18 MiB`; `k=64`: `735.40 MiB`) and uncompressed `93M R28 Dense` (`3.4492 BPB`, `1,058.0 MiB`) with `53.9x` fewer QKV parameters! On a `28nm` passive `RRAM-CMOS` resistive mesh, `KCL` settles $(I + tau L) V = S^top P$ in `0.93 ns` (`7.07 ns` w/ DAC, `0` digital iterations, `0.613 uJ/tok` across 8 layers including `97.1%` 8-bit ADC/DAC boundary energy).

#table(
  columns: (34%, 13%, 11%, 11%, 11%, 10%, 10%),
  inset: 4.0pt,
  align: (left, right, right, right, right, right, right),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 2 or row == 4 or row == 5 { rgb("#EEF6F0") } else { white },
  table.header(
    [*`93M`-Class (`8L, d=1024, B=1, W=64`) CUDAGraph*], [*QKV Params*], [*Peak VRAM*], [*RTRL Trace*], [*Throughput*], [*NVML Gross*], [*`enwik8` BPB*],
  ),
  [`R28 Dense All8-DualSketch 2x4`], [`25.17M (1.0x)`], [`1,058.0 MiB`], [`432.2 MiB`], [`2,259.0/s`], [`76.19 mJ/t`], [`3.4492`],
  [*`R29-1B 1D Elastic Green+Ridge (k=128)`*], [*`0.44M (56.9x↓)`*], [*`752.2 MiB`*], [*`231.2 MiB`*], [*`2,407.7/s`*], [*`61.67 mJ/t`*], [`3.4351`],
  [`R29-1A Physics 3D Screened Gravity (M=2)`], [`0.39M (64.0x↓)`], [`1,025.0 MiB`], [`432.2 MiB`], [`1,826.6/s`], [`102.98 mJ/t`], [`3.5288`],
  [*`R30-1A Chem Morse-Pauli + Homeostasis`*], [`0.42M (60.2x↓)`], [`1,337.2 MiB`], [`432.2 MiB`], [`1,501.0/s`], [`127.41 mJ/t`], [*`3.4083`*],
  [*`R30-6a Real PDB 4AKE 3D Fold (k=128)`*], [*`0.47M (53.9x↓)`*], [*`757.4 MiB`*], [*`235.7 MiB`*], [*`2,382.0/s`*], [*`62.94 mJ/t`*], [*`3.4055`*],
  [`R30-1B Real 4AKE Fold + Allosteric MWC`], [`0.86M (29.3x↓)`], [`795.4 MiB`], [`266.4 MiB`], [`1,871.7/s`], [`78.08 mJ/t`], [`3.4160`],
)
#text(size: 8.0pt, fill: rgb("#444444"))[
  *Table 4:* `93M`-architecture `B = 1` CUDA-Graph & `40 Hz` NVML comparison across dense (`R28`), 3D physics (`R29`), chemistry (`R30-1A`), and experimental `4AKE` protein-folded (`R30-6a/1B`) forward RTRL (`RTX 5080`; `R29-1A` row from `R29B`, remaining 5 rows co-measured in `R30B`).
]

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("/assets/fig16_r28_all8_dualsketch_93m_b1.png", width: 100%),
    image("/assets/fig21_r30_93m_4ake_allosteric_cudagraph.png", width: 100%),
  ),
  caption: text(size: 8.2pt)[*(Left, Camp 7 `R28`)* `FP64` unbiased dual-sketch convergence & `3.79x` VRAM reduction activating Key RTRL across all 8 layers (`1,058 MiB`, `2,260 tok/s`). *(Right, Camp 9 `R30`)* Real PDB (`1UBQ/4AKE`) 3D Kirchhoff non-local Green's energy (`195x–990x` spectral gap) and `93M B = 1` `enwik8` record **`3.4055 BPB`** (`757 MiB`, `2,382 tok/s`).]
)

= Closing Three Structural Wounds: Quantum-Zeno vs. Coherent Stiefel Sketching, Zero-Threshold Iso-Norm Homeostasis, and Pin-Dominant Michaelis-Menten Protein Folds (`R31`)

Camp 10 (`Round 31`) directly targets the three failure modes disclosed in v3.6—the `16,384`-step `4x4` dual-sketch collapse (`20.37%`), reliance on the hardcoded amplitude threshold `relu(||x_t||_2 - 2.6)`, and small-dimension `d = 64` pin starvation (`64` pins) / `93M` `MWC` throughput drag (`1,871.7 tok/s`)—under four pre-registered prediction gates (`1 HIT`, `2 PARTIAL HIT`, `1 MISS`):

#thm_box("Theorem 4 (Quantum-Zeno Stiefel Transport, Zero-Threshold Iso-Norm Homeostasis, and Smooth Michaelis-Menten Folded RTRL — R31-1..3)")[
  *(i) Adiabatic Quantum-Zeno Stiefel Parallel Transport (`R31-1`):* Rotating orthonormal sketch frames $tilde(U)_A^((w+1)) = tilde(U)_A^((w)) exp(epsilon Omega)$ ($Omega^top = -Omega$) across window boundaries with covariant trace transport $E_k^((w)) <- T_(w -> w+1) E_k^((w))$ ($T_(w -> w+1) = tilde(U)_A^((w+1)) (tilde(U)_A^((w)))^top$) attenuates projected sensitivity energy only quadratically as $(cos epsilon)^W approx 1 - W epsilon^2 / 2$: across `256` windows (`16,384` steps, $d_k = 8, m_A = 4$), naive per-window I.I.D. resampling evaporates trace norm to $1.78 times 10^(-46)$, whereas `epsilon = 0.020` preserves **`95.01%`** trace norm (`min` 8D coverage eigenvalue `0.000` $->$ `0.349`), matching `100%`-Autograd BPTT at full rank to $5.55 times 10^(-15)$ (`+0.38 MiB` gauge-factored overhead on `93M`).
  *(ii) Zero-Threshold Causal Iso-Norm Homeostatic Surprise (`R31-2`):* On an adversarial **Iso-Norm spherical stream** ($norm(x_t)_2 equiv 3.0$ for background carrier, queries, distractors, and overwrites under random $Q_("orth") in O(32)$ basis rotation; `FP64` deviation $8.88 times 10^(-16)$), `R28`'s `relu(||x_t||_2 - 2.6)` outputs constant `0.4000` (`AUROC = 0.5000`). Strict `t-1` causal precision surprise $z_t = d^(-1/2) norm((x_t - mu_(t-1)) / sqrt(sigma_(t-1)^2 + epsilon_s))_2$ paired with Turrigiano integral threshold homeostasis $theta_t = theta_(t-1) + eta_theta (bold(1)[z_t > theta_(t-1)] - p^*)$ ($theta_0 = 0, p^* = 0.02 -> 1.982%$ steady rate, `0` hardcoded thresholds, `0.0`-bit future leakage) achieves **`AUROC = 1.0000`** (`0.0%` false query writes) and exact `FP64` forward RTRL ($1.42 times 10^(-14)$).
  *(iii) Pin-Dominant `(0,+4)` PDB Fold + Smooth Diagonal Michaelis-Menten Saturation (`R31-3`):* Removing the redundant `+1` peptide ridge and replacing rank-$r_a$ `MWC` matrices with grouped input-side Michaelis-Menten saturation $alpha_("in", j)(x_t) = (1 + "softplus"(a_(g(j))) r_(t,j)) / (1 + "softplus"(b_(g(j))) r_(t,j))$ ($r_(t,j) = sqrt(x_(t,j)^2 + epsilon_m^2)$) expands `d = 64` 3D `1UBQ` pins **`5.06x`** (`64` $->$ **`324` pins**, `324 + 128 + 60 = 512 <= 512`, `rank = 64/64`) while preserving exact `G_L` anchor factorization (`0` extra `Zv` dual-sketch bloat, `FP64` error $4.22 times 10^(-15) .. 7.11 times 10^(-15)$).
]

*1. `R31-A1` Verdict (`16,384`-Step `4x4` Sketch Rescue & Stationary Coherent Frame Law):* At `Regime II Delta = 16,384` (`tw = 3,520`, `271.5 MiB` = `41.6%` less VRAM than `Exact` `464.7 MiB`), `Adiabatic Zeno 4x4` (`epsilon_A = 0.0015`) reaches **`47.30 ± 18.95%`**, rescuing `Naive I.I.D.` (`17.17 ± 4.31%`, `+30.13%p`) and `R28 Frozen 4x4` (`20.37 ± 2.28%`), while **honestly missing our pre-registered `81.0%` prediction (`MISS`)**. Crucially, an unconfounded control **`1b Coherent Frozen 4x4` (`epsilon = 0`, batch-shared Stiefel frame + standard AdamW `gr^2` second moment `VarCalib=False`)** jumps to **`68.52 ± 14.60%` (`[55.6%, 84.3%, 65.7%]`)**, proving two causal facts: *(a)* `R28`'s `20.37%` failure stemmed jointly from per-sample batch basis incoherence across `B = 64` and `VarCalib=True`'s `3–5x` effective-LR amplification on `Wk/Wphs`; and *(b)* because $H times m_A = 16 > 6$ entities, closed-loop $W_k$ co-adaptation locks onto a stationary coherent frame more stably than a rotating frame (`5.28 rad` cumulative drift + `wd = 0.04` decay, echoed on `93M B = 1`: `Frozen 3.4529` vs. `Zeno 3.4670 BPB`).

*2. `R31-A2` Verdict (Iso-Norm `||x_t||_2 === 3.0` Zero-Threshold Homeostasis):* On the `32D` rotationally randomized Iso-Norm 6-entity overwrite stream, `SongRyeon R28` collapses to **`13.59 ± 0.77%` (`Delta = 1,024`) and `11.99 ± 1.65%` (`Delta = 4,096`)**. Feeding the *bit-identical* `Theorem R31-2` causal homeostatic stream to all four online/backprop architectures, **`SongRyeon + R31-2` (`0%` Autograd) reaches `99.44 ± 0.64%` (`[98.74%, 100.0%, 99.58%]`) at `Delta = 4,096` (`tw = 880` updates — beating our `66.0%` prediction by `+33.44%p`)**, crushing `Stateful TBPTT-64` (`13.38 ± 1.77%`), `Selective 1D SSM RTRL` (`384` scalars, `11.71 ± 1.40%`), and `Frozen-Write TTT` (`21.21 ± 2.31%`)! At shorter `Delta = 1,024` (`tw = 13.75 times 16 = 220` updates), `SongRyeon + R31-2` still ranks #1 (**`45.23 ± 13.42%`** vs. `24.35%` `1D SSM`), honestly missing our `>= 85%` 1K sub-gate (`PARTIAL HIT`) because 6-entity key orthogonalization requires `~500–800` updates.

*3. `R31-A3 & R31-B` Verdict (`d = 64` `1UBQ` 2K Reversal & `93.0M B = 1` Paired-Seed `4AKE` + Michaelis-Menten):* Under strict `<= 1,536` QKV parameters at `d = 64`, `R31-3b` (`324` `1UBQ` pins + `(0,+4)` helix + `60` MM) lifts `R30-6c` (`33.63% / 40.26%`) to `51.65 ± 17.27%` (`1K`) and **`63.37 ± 14.78%` (`Delta = 2,048`)**, **overtaking both `1D Physics R29-1B` (`50.45 ± 11.27%`, `+12.92%p`) and `Shuffled-PDB` (`48.23 ± 16.58%`, `+15.14%p`) on `3/3` seeds at `Delta = 2,048`** (while trailing `1D Physics` `58.79%` at `1K`, `PARTIAL HIT`). At **`93.0M B = 1 CUDAGraph`** (strictly resetting CPU & CUDA Philox RNG `seed = 11` before each mode to eliminate `R30-B`'s `±0.015 BPB` `BF16-SR` stochastic-rounding order variance), `R31-3` (`4AKE (0,+4) + MM`, `71.05M` total / `8.62x` QKV compression) hits **`761.25 MiB`** (locked prediction: `761 MiB`, net `+1.50 MiB` RTRL trace after `-4.5 MiB` `+1` ridge removal + `6.0 MiB` MM traces), accelerates throughput **`+20.4%`** over `R30-1B MWC` (`1,871.7` $->$ **`2,254.5 tok/s`**, `49.31` dynamic / `67.35` gross `mJ/tok`), and ranks **#1 on paired-seed `enwik8` (`3.4232 BPB`)** ahead of `R30-6a Static` (`3.4247 BPB`; unfixed-RNG `R30-B` run: `3.4055 BPB`) and `R28 Dense` (`3.4529 BPB`).

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("/assets/fig22_r31_zeno_and_isonorm_homeostasis.png", width: 100%),
    image("/assets/fig23_r31_pindominant_1ubq_and_93m_michaelis.png", width: 100%),
  ),
  caption: text(size: 8.1pt)[*(Left, Camp 10 `R31-1 & R31-2`)* `FP64` Quantum-Zeno survival (`95.0%`), `16K` `4x4` coherent Stiefel rescue (`68.52%`), and Iso-Norm (`||x_t||_2 === 3.0`) zero-threshold homeostasis (**`99.44%`** at `4K` vs. `12.0%` `R28` & `11.7%` `1D SSM`). *(Right, `R31-3`)* `d = 64` `324`-pin `1UBQ` `3/3`-seed overtake at `2K` (`63.37%`) and `93M B = 1` `4AKE + Michaelis-Menten` (`761.25 MiB`, `2,254.5 tok/s`, paired-seed #1 `3.4232 BPB`).]
)

= Explicit Limitations and Structural Failure Boundaries

1. *Offline Large-Batch Short-Context Pretraining:* When batch throughput is large (`B = 48`) and dependencies lie mostly inside `< 96` tokens (`enwik8`), `8-Hop` `Stateful TBPTT-96` (`1.3642 BPB`) outperforms `1-Hop` `SongRyeon R25` (`1.4507 BPB`). SongRyeon does *not* universally replace backpropagation for offline foundation-model pretraining.
2. *Optimizer-Matched `B = 1` Short-Window Cost:* Under strict `BF16-SR + Lion + CUDAGraph` parity, `TBPTT-64` remains `~1.24x` faster than passive-decay `R27 Fused Mk` (`Zv + Mk`, `674 MiB`, `18.7%` less VRAM) and `~1.4x` faster than `R27 EventGate-Sk4` (`890 MiB`, `+7.3%` VRAM), while losing all `> 64`-step credit; against `> 64`-step `Checkpointing BPTT`, `R27` is `~9–10x` faster and `5.5–7.2x` smaller at `L = 65,536`.
3. *Sample-Cycle Threshold (`220` Steps at `1K` Iso-Norm, `6.45x/2.73x Delta` at `16K/65K`) & Moving-Subspace Drift:* While `R31-A1 1b` lifts `16K` `4x4` sketching to `68.52%` (`271.5 MiB`) and `R31-2` reaches `99.44%` on Iso-Norm `Delta = 4,096` (`880` updates), short update budgets (`220` updates at `Delta = 1,024` Iso-Norm = `45.23%`; `tw = 1,650` at `16K` = `19.19%`; `2.73x Delta` at `65K` = `10.80%` `R28`, `12.18%` 3-seed `Checkpointing BPTT`, vs. `20.00%` `1D SSM`) remain credit-cycle-constrained, and continuous Stiefel rotation (`47.30%`) incurs moving-subspace drift relative to a stationary batch-coherent frame (`68.52%`; infinite gauge-factored Zeno streams also require periodic gauge flushing every `256–512` windows). At `d = 64`, `R31-3b` overtakes `1D Physics` at `Delta = 2,048` (`63.37%` vs. `50.45%`) while still trailing on short `Delta = 1,024` (`51.65%` vs. `58.79%`).
4. *Isotropic White-Noise Sphere vs. Carrier-Relative Directional Surprise:* `Theorem R31-2` eliminates hardcoded norm thresholds via directional precision surprise relative to a quiescent carrier distribution; on a strictly zero-mean isotropic white-noise sphere with no statistical background anisotropy (or with zero novelty cue at all, `R27A` blind-gate `8.75%`), instantaneous marginal surprise has `O(1 / sqrt(Delta))` cold-start SNR without sequence-predictive residuals.
5. *Checkpointing Stride & `B = 1` Multi-Seed Stochastic-Rounding Variance:* In `R27A`, `Checkpointing BPTT` updates every `stride in {4, 12, 28, 64}` windows to bound $O(Delta)$ replay runtime. In `93M B = 1` 400-step `BF16-SR Lion` runs, CUDA Philox RNG seed variation contributes `~±0.015 BPB` natural variance (`R30-6a`: `3.4247` under paired `seed = 11` vs. `3.4055` unfixed RNG), motivating multi-seed `B = 1` reporting in future rounds. Experiment `5B` is a zero-personal-data procedural MDP.

= References

#set text(size: 8.3pt)
- Bahar, I., Atilgan, A. R., & Erman, B. (1997). Direct evaluation of thermal fluctuations in proteins using a single-parameter harmonic potential (`GNM`). _Folding and Design_, 2(3), 173–181.
- Benzing, F., Gauy, M. M., Mujika, A., Martinsson, A., & Steger, A. (2019). Optimal Kronecker-sum approximation of real time recurrent learning (`OK-RTRL`). _ICML 2019_, PMLR 97, 604–613.
- Briggs, G. E., & Haldane, J. B. S. (1925). A note on the kinetics of enzyme action (`Michaelis-Menten` steady state). _Biochemical Journal_, 19(2), 338–339.
- Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training deep nets with sublinear memory cost. _arXiv:1604.06174_.
- Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. _arXiv:2312.00752_.
- Huh, J. (2026). Gated fast-weight eligibility traces and Sylvester-congruence plasticity (v1–v3.6). _Zenodo_, `doi:10.5281/zenodo.25549123`.
- MacKay, M., Vicol, P., Ba, J., & Grosse, R. B. (2018). Reversible recurrent neural networks. _NeurIPS 2018_.
- Misra, B., & Sudarshan, E. C. G. (1977). The Zeno's paradox in quantum theory. _J. Math. Phys._, 18(4), 756–763.
- Monod, J., Wyman, J., & Changeux, J.-P. (1965). On the nature of allosteric transitions: A plausible model (`MWC`). _J. Mol. Biol._, 12(1), 88–118.
- Mujika, A., Meier, F., & Steger, A. (2018). Approximating real-time recurrent learning with random Kronecker factors (`KF-RTRL`). _NeurIPS 2018_.
- Orvieto, A., Smith, S. L., Gu, A., Fernando, A., Gulcehre, C., Pascanu, R., & De, S. (2023). Resurrecting recurrent neural networks for long sequences (`LRU`). _ICML 2023_.
- Pai, S., et al. (2023). Experimentally realized in situ backpropagation for deep learning in photonic neural networks. _Science_, 380(6643), 398–404.
- Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. _ICML 2021_.
- Schoenberg, I. J. (1938). Metric spaces and completely monotone functions. _Annals of Mathematics_, 39(4), 811–841.
- Tallec, C., & Ollivier, Y. (2018). Can recurrent neural networks warp time? (`Chrono init`). _ICLR 2018_.
- Turrigiano, G. G., Leslie, K. R., Desai, N. S., Rutherford, L. C., & Nelson, S. B. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. _Nature_, 391, 892–896.
- Xue, Z., et al. (2024). Fully forward mode training for optical neural networks. _Nature_, 632, 280–286.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta rule. _ICLR 2025_.
- Zucchet, N., Meier, R., Schug, S., Mujika, A., & Sacramento, J. (2023). Online learning of long-range dependencies (`Online LRU`). _NeurIPS 2023_.
