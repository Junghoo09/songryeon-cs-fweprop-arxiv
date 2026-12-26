#set page(
  paper: "us-letter",
  margin: (top: 21mm, bottom: 21mm, left: 22mm, right: 22mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: rgb("#555555"), style: "italic")
      Sylvester-Congruence Plasticity, Left-Sketched Forward RTRL, and Survival-Tone State Vessels (v2 Preprint)
      #h(1fr)
      J. Huh (2026)
      #v(2pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#CCCCCC"))
    ]
  },
  footer: context [
    #set text(size: 9pt, fill: rgb("#444444"))
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
    #h(1fr)
  ]
)

#set text(font: ("Times New Roman", "Georgia", "Liberation Serif"), size: 10pt, fill: rgb("#111111"), lang: "en")
#set par(leading: 0.58em, justify: true)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(8pt)
  text(size: 12pt, weight: "bold")[#it]
  v(3pt)
}
#show heading.where(level: 2): it => {
  v(5pt)
  text(size: 10.5pt, weight: "bold")[#it]
  v(2pt)
}
#show table.cell: set par(justify: false)

#let thm_box(title, body) = block(
  width: 100%,
  fill: rgb("#F7F8FA"),
  stroke: (left: 2.5pt + rgb("#1F3B2D"), top: 0.4pt + rgb("#D6DBE0"), right: 0.4pt + rgb("#D6DBE0"), bottom: 0.4pt + rgb("#D6DBE0")),
  inset: (x: 10pt, y: 8pt),
  radius: 2pt,
)[
  *#title.* #emph[#body]
]

#align(center)[
  #line(length: 100%, stroke: 1.4pt + black)
  #v(7pt)
  #text(size: 15.5pt, weight: "bold")[
    Sylvester-Congruence Plasticity, Left-Sketched Forward RTRL,\
    and Survival-Tone State Vessels for Zero-Backpropagation Continual Learning
  ]
  #v(7pt)
  #line(length: 100%, stroke: 0.6pt + black)
  #v(8pt)
  #text(size: 11pt, weight: "bold")[Junghoo Huh] #super[1] \
  #v(2pt)
  #text(size: 9.2pt, fill: rgb("#333333"))[
    #super[1] Independent Researcher (SongRyeon Continuity Intelligence Project) \
    Concept DOI: `10.5281/zenodo.25549123` · Repository: `https://github.com/Junghoo09/songryeon-cs-fweprop-arxiv` \
    Preprint Version 2.0 — December 26, 2026 (0% Reverse-Mode Autograd Locked Evaluation)
  ]
]

#v(8pt)

#block(
  width: 100%,
  inset: (x: 18pt, y: 9pt),
  fill: rgb("#FAFAFA"),
  stroke: 0.5pt + rgb("#DDDDDD"),
)[
  #align(center)[#text(weight: "bold", size: 9.8pt)[Abstract]]
  #v(3pt)
  #set text(size: 9.3pt)
  Online local learning without backpropagation-through-time (BPTT) promises $O(1)$-memory continual adaptation on non-von-Neumann substrates, yet existing local rules hit three empirical walls identified in v1 of our SHA-256-locked zero-autograd benchmark (`round9_why_locked.py`): (i) long-horizon credit decay on overloaded length-836 associative recall without intermediate query hints (`29.74%` vs. `82.61%` full BPTT), (ii) late-epoch divergence spikes in spatial predictive coding (PC) caused by indefinite lateral whitening matrices under analog state noise and feedback mismatch, and (iii) catastrophic forgetting and lack of self-preserving action selection under non-stationary `batch = 1` streaming.

  In this v2 study—evaluated strictly under the *unmodified* v1 SHA-256 referee harness (`forbid_autograd()` enforced) and identical `39,386`-scalar per-sample state budget—we introduce three mechanisms that resolve these failure modes:
  *(1) Left-Sketched Forward RTRL for Delta Fast Weights:* exploiting the algebraic right-action of Delta-rule erasure ($S_(t+1) = gamma_t S_t + eta_t (v_t - S_t k_t) k_t^top$), we project the 16-dimensional left value space onto signed-Hadamard sketch rows ($m = 4$ orthogonal rows for `fw_Weta`, $m = 1$ row for context inputs), compressing per-row forward sensitivities $16 times$ (`1,024` $->$ `64` scalars across 4 heads) to restore exact unbiased 836-step gate credit (FP64 finite-difference error $1.60 times 10^(-11)$), lifting `L = 836` unhinted recall from **`29.74%` to `76.04%`** (`1,460 / 1,920`, median `82.03%`, best seed `91.67%`).
  *(2) Sylvester-Congruence Lateral Precision & Dual-Timescale Soft-Lion:* adding one quadratic rank-1 completion closes anti-Hebbian lateral whitening into an exact congruence $M_(t+1) = P_t tilde(M)_t P_t^top$, guaranteeing $lambda_min (M_t) > 0$ for all $t -> infinity$ by Sylvester's Law of Inertia. Across 5 seeds on Penn Treebank (PTB, 1.91M parameters), spikes drop to **`0 / 20`** in both clean (`1.7691` epoch-5 / `1.8403` epoch-3 test BPC, outperforming historical 3-epoch full BPTT `1.8612` BPC on `5 / 5` seeds by epoch 5) and `2%` analog state noise + `10%` feedback mismatch (`2.4062` BPC vs. `5.5984` in v1); coupled with a Benna–Fusi two-timescale cascade, `batch = 1` continual streaming (`A1` $->$ `B` $->$ `A2`) achieves positive re-adaptation gain on **`5 / 5` seeds** (`+0.1468` online / `+0.3035` validation BPC).
  *(3) Survival-Tone (`Vedana`) Multi-Timescale State Vessels & Content-Addressed Lineage:* in a 5-seed zero-autograd dyadic latent-regime ablation, coupling an $8 times 8$ multi-timescale state matrix with homeostatic survival-tone three-factor plasticity yields **`96.00 / 96` survival turns** (`0.0%` failure, `95.86%` partner prediction) versus `19.08` (prediction error alone) and `71.37` (memoryless survival tone), while separating code-owned `Absolute` SHA-256 leaves from `Relative` (`1:1`) and `Mixed` (bundle) summaries prevents self-hallucinated memory corruption.
]

= Introduction and Continuity from Version 1

Backpropagation-through-time (BPTT) computes exact gradients in $O(1)$ backward passes per step, but stores an $O(L)$ activation tape across sequence length $L$ and requires symmetric transpose weights unavailable in physical mixed-signal synapses. In Version 1 of this project (`DOI: 10.5281/zenodo.25549124`), we enforced a strict **Player $!=$ Referee** protocol: an immutable SHA-256-locked evaluation harness (`round9_why_locked.py`) traps `torch.Tensor.backward` and `torch.autograd.grad` at runtime (`forbid_autograd()`), audits exact per-sample recurrent state scalars (`39,386` scalars/sample), and injects per-tick analog state noise (`2%`) and fixed feedback weight asymmetry (`10%`).

While v1 established byte-constant $O(1)$ streaming memory (`2.90 MiB` from $L=64$ to $L=4,096$) and isolated the $1/(1-a)$ DC-offset boundary for 50 ns switched-capacitor traces, it also exposed three severe open bottlenecks:
1. *Wall 1 (Long-Horizon Gate Blindness at $L = 836$):* On overloaded associative recall with zero intermediate target hints (`0 / 1,920`), compressed key traces plateaued at **`29.74%`** (`571 / 1,920`) vs. `82.61%` for full BPTT.
2. *Wall 2A (Late-Epoch Spatial PC Divergence Spikes):* On 1.91M-parameter character-level PTB language modeling, local predictive coding beat BPTT in early epochs but suffered catastrophic late-epoch spikes (e.g., Seed 9 jumping `1.90` $->$ `4.07` BPC clean and `6.41` BPC noisy; `3/20` to `9/20` transition spikes).
3. *Wall 2B & Agency (Continual Streaming Forgetting and Valueless Prediction):* Under `batch = 1` domain shifts (`Shakespeare A1` $->$ `PTB B` $->$ `Shakespeare A2` at `2%` noise), local weights suffered severe negative transfer (`-3.1704` BPC `A2` loss in v1), and pure prediction-error minimization lacked an operational mechanism to stabilize survival-relevant behaviors over unobservable quiet intervals.

This paper resolves all three walls *without altering a single byte* of the locked v1 evaluation harness (`SHA-256: 31d97e45...`) or expanding the `39,386`-scalar state ledger.

= Theoretical Contributions (0% Autograd)

== Sylvester-Congruence Lateral Precision Invariant

In multi-layer spatial predictive coding, lateral precision matrices $M_t in RR^(d times d)$ approximate regularized inverse covariance $(lambda I + Sigma_a)^(-1)$ via rank-1 anti-Hebbian updates on bounded activations $a_t = tanh(z_t) in [-1, 1]^d$. Standard local rules symmetrize the first-order matrix Riccati step using a Jordan product:
$ M_(t+1)^("Jordan") = (1 - eta_1 lambda) M_t + eta_1 I - (eta_1 / 2) (M_t a_t a_t^top + a_t a_t^top M_t). $
Crucially, for any $M_t succ 0$ and any vector $a_t$ that is *not* an eigenvector of $M_t$, the rank-2 Jordan product $M_t a_t a_t^top + a_t a_t^top M_t$ possesses one strictly positive and one strictly negative eigenvalue. When $M_t$ becomes ill-conditioned during training ($kappa(M_t) >> 1$), the off-diagonal coupling overwhelms the small diagonal entries of $M_t$, driving $lambda_min (M_(t+1)^("Jordan")) < 0$ (reproduced in FP64: $lambda_min = -0.002074$). Once $M_t$ turns indefinite, preconditioned local descent flips into *gradient ascent* along the negative eigenvector, causing the Seed 9/11 BPC explosion.

#thm_box("Theorem 1 (Sylvester-Congruence Positive-Definite Invariant)")[
  Let $M_0 succ 0$, $lambda > 0$, $a_t in [-1, 1]^d$, and step size $eta_1 = 0.25 / (lambda + 0.6 d)$. Define $tilde(M)_t = (1 - eta_1 lambda) M_t + eta_1 I$ and update $M_t$ via the rank-2 local rule
  $ M_(t+1) = tilde(M)_t - (eta_1 / 2)(m_t a_t^top + a_t m_t^top) + (eta_1^2 / 4)(a_t^top m_t) a_t a_t^top, quad m_t = tilde(M)_t a_t. $
  Then: (i) $M_(t+1) = P_t tilde(M)_t P_t^top$ where $P_t = I - (eta_1 / 2) a_t a_t^top$ has eigenvalues bounded in $[0.7916, 1.0]$; (ii) by Sylvester's Law of Inertia, $M_t succ 0$ ($lambda_min (M_t) > 0$) holds strictly for all $t >= 0$ under arbitrary adversarial or noisy activation streams; and (iii) $M_(t+1)$ agrees with the exact inverse-covariance step to first order $O(eta_1)$.
]

*Proof.* Since $a_t in [-1, 1]^d$, $norm(a_t)_2^2 <= d$. Thus $(eta_1 / 2) norm(a_t)_2^2 <= (0.125 d) / (lambda + 0.6 d) < 0.125 / 0.6 = 5 / 24 approx 0.2083 < 1$, so $P_t = I - (eta_1 / 2) a_t a_t^top$ is symmetric positive definite with minimum eigenvalue $1 - (eta_1 / 2) norm(a_t)_2^2 > 19/24$, and $1 - eta_1 lambda > 0$. Because $M_t succ 0 => tilde(M)_t succ 0$, the algebraic identity $P_t tilde(M)_t P_t = tilde(M)_t - (eta_1 / 2)(tilde(M)_t a_t a_t^top + a_t a_t^top tilde(M)_t) + (eta_1^2 / 4)(a_t^top tilde(M)_t a_t) a_t a_t^top$ (verified in FP64 to $9.95 times 10^(-14)$) is a congruent transformation by an invertible matrix $P_t$, preserving strict positive definiteness for all $t$. $square.stroked$

== Left-Sketched Forward RTRL on Delta-Rule Fast Weights

Forensic inspection of v1's `Round9RecallSolver` revealed why `L = 836` unhinted recall stalled at `29.74%`: the fast-weight retention gate $gamma_t = sigma(w_gamma c_(t-1, 64) + b_gamma)$ reads exclusively from Master Context Neuron 64, while the write gate $eta_t$ reads neurons `64..77`. In v1, truncated local traces transmitted *exact zero* credit from historical write events ($t < L-2$) back to `t1_Wa[:, 64:78]` and `t1_Wu[:, 64:78]`, leaving $gamma_("noise") approx 0.988$ across 810 distractor tokens ($0.988^(810) approx 5.7 times 10^(-5)$ memory survival). Full forward RTRL over $H = 4$ heads of $S_t in RR^(d_v times d_k)$ ($d_v = d_k = 16$, `1,024` scalars) would require `1,024` scalars *per tracked parameter*, violating the locked `39,386`-scalar state ledger.

#thm_box("Theorem 2 (Exact Commutation & Unbiasedness of Left-Sketched Delta RTRL)")[
  Consider Delta-rule fast weights $S_(t+1) = gamma_t S_t + eta_t (v_t - S_t k_t) k_t^top in RR^(d_v times d_k)$ ($d_v = d_k = 16$) with terminal readout loss $cal(L) = g_r^top S_L q_L$. For any parameter $theta$ governing historical gates $(eta_tau, gamma_tau)$, the exact forward sensitivity $J_t^(theta) = (d S_t) / (d theta) in RR^(d_v times d_k)$ evolves as $J_(t+1)^(theta) = J_t^(theta) (gamma_t I - eta_t k_t k_t^top) + D_t^(theta)$, where homogeneous erasure acts exclusively on the *right* ($d_k$). Let $U = [u_1, dots, u_m]^top in {-1, +1}^(m times d_v)$ draw $m in {1, 4}$ mutually orthogonal rows from a column-sign-flipped $16 times 16$ Hadamard matrix ($EE[(1 / m) U^top U] = I_(16)$). Then the compressed trace $E_t^(theta) = U J_t^(theta) in RR^(m times d_k)$ ($16 times$ compression per sketch row: `64` scalars across 4 heads vs. `1,024`) obeys the exact projected recurrence
  $ E_(t+1)^(theta) = gamma_t E_t^(theta) - eta_t (E_t^(theta) k_t) k_t^top + U D_t^(theta), $
  and the terminal estimator $hat(nabla)_(theta) cal(L) = (1 / m) (U g_r)^top (E_L^(theta) q_L)$ is an *exact unbiased estimator* of the full 836-step BPTT gradient: $EE_U [hat(nabla)_(theta) cal(L)] = nabla_(theta) cal(L)$.
]

*Proof & Ledger Fit.* Linearity on the left commutes with right multiplication by $(gamma_t I - eta_t k_t k_t^top)$ at every step $t = 1, dots, L$: $U J_(t+1)^(theta) = (U J_t^(theta))(gamma_t I - eta_t k_t k_t^top) + U D_t^(theta)$. Because independent random column signs $s_i in {-1, +1}$ yield $EE[u_(c, i)^2] = 1$ and $EE[u_(c, i) u_(c, j)] = 0$ ($i != j$), we have $EE_U [(1 / m) U^top U] = I_(16)$ and $EE_U [(1 / m) g_r^top U^top U J_L^(theta) q_L] = g_r^top J_L^(theta) q_L = nabla_(theta) cal(L)$. In FP64 verification (`verify_theorems_fp64.py`), the full $m = 16$ Hadamard average matches central finite differences to **`1.60e-11`** across all recurrent and gate parameters. In `graft19_recall.py`, reallocating v1's `15,360`-scalar `E_eta` buffer into `256` sketch scalars (`U` of shape `4x4x16`) plus `236` trace rows (`15` `fw_Weta` weights $times$ `4` directions `= 60` rows + `176` `m = 1` Master Neuron 64/65 & context bias rows) $times$ `64` scalars `= 15,104` scalars matches the locked **`39,386`-scalar** ledger to the exact integer (`15,104 + 256 = 15,360`). $square.stroked$

= Five-Seed Locked-Harness Results (Round 19A, 0% Autograd)

All neural experiments were executed across the 5 pre-registered seeds (`7, 8, 9, 10, 11`) under the unmodified `round9_why_locked.py` referee (`forbid_autograd()` active, `0` `.backward()` / `.grad()` calls).

== Wall 1: Unhinted Overloaded Recall at $L = 836$ (`39,386` State Scalars)

Each seed trains for 900 steps on zero-hint overloaded sequences ($L in {26, 74, 218}$) and evaluates zero-shot extrapolation at **`L = 836`** (`384` episodes/seed, `1,920` total; `0 / 1,920` intermediate target hints). Combining Left-Sketched Forward RTRL with centered 2-phase terminal Spatial PC (`56` ticks, $beta = 0.10$) lifts 5-seed recall by **`+46.30` percentage points** over v1 (`Round 9`).

#table(
  columns: (13%, 17%, 17%, 19%, 15%, 19%),
  inset: 5.5pt,
  align: (center, right, right, right, right, right),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 6 { rgb("#EEF6F0") } else { white },
  table.header(
    [*Seed*], [*v1 Round 9 ($M_k$)*], [*Round 10B Control*], [*v2 Round 19A (Ours)*], [*Gain vs. v1*], [*Overwrite Subset*],
  ),
  [Seed 7], [`178/384 (46.35%)`], [`165/384 (42.97%)`], [*`315/384 (82.03%)`*], [`+35.68%p`], [`56/63 (88.89%)`],
  [Seed 8], [`82/384 (21.35%)`], [`70/384 (18.23%)`], [*`199/384 (51.82%)`*], [`+30.47%p`], [`46/70 (65.71%)`],
  [Seed 9], [`89/384 (23.18%)`], [`63/384 (16.41%)`], [*`333/384 (86.72%)`*], [`+63.54%p`], [`55/62 (88.71%)`],
  [Seed 10], [`118/384 (30.73%)`], [`70/384 (18.23%)`], [*`261/384 (67.97%)`*], [`+37.24%p`], [`44/50 (88.00%)`],
  [Seed 11], [`104/384 (27.08%)`], [`114/384 (29.69%)`], [*`352/384 (91.67%)`*], [`+64.58%p`], [`60/61 (98.36%)`],
  [*5-Seed Total*], [*`571/1920 (29.74%)`*], [*`482/1920 (25.10%)`*], [*`1460/1920 (76.04%)`*], [*`+46.30%p`*], [*`261/306 (85.29%)`*],
)
#text(size: 8.5pt, fill: rgb("#444444"))[
  *Table 1:* Unhinted `L = 836` associative recall (`39,386` exact state scalars/sample, `0%` autograd). Median `82.03%`, sample SD `16.17%p`, exact two-sided sign-flip $p = 0.0625$ (minimum achievable for $n=5$). Historical full-BPTT oracle ceiling is `82.61%`. Mean learned gate selectivity reaches $eta_("STORE") = 0.6419$, $eta_("NOISE") = 0.0708$, $gamma_("NOISE") = 0.9904$.
]

== Wall 2A: 5-Epoch PTB Stability Under Clean and `2%` Analog Noise + `10%` Mismatch

To silence zero-mean analog noise random walks on quiescent synapses, we pair Sylvester-Congruence lateral precision with an SNR-normalized local `Soft-Lion` update $Delta p = -eta_p tanh(u_p / (tau "rms"_p))$. Across 20 epoch-to-epoch transitions (`5 seeds` $times$ `4 transitions`), spikes ($>+0.25$ BPC jump) drop to **`0 / 20`**, and every lateral matrix across all 150 checkpoints satisfies $lambda_min (M_("lat")) >= +0.00180 > 0$.

#table(
  columns: (27%, 9%, 9%, 9%, 9%, 9%, 10%, 9%, 9%),
  inset: 5pt,
  align: (left, right, right, right, right, right, right, right, center),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 3 or row == 6 { rgb("#EEF6F0") } else { white },
  table.header(
    [*Condition (Epoch-5 Test BPC $arrow.b$)*], [*S7*], [*S8*], [*S9*], [*S10*], [*S11*], [*Mean*], [*Median*], [*Spikes*],
  ),
  [Clean · v1 Round 9 (Jordan)], [`1.7550`], [`2.7129`], [`3.0472`], [`2.7138`], [`1.7603`], [`2.3979`], [`2.7129`], [`3/20`],
  [Clean · Round 10B Control], [`1.7544`], [`1.7501`], [`4.0749`], [`1.7516`], [`1.7547`], [`2.2171`], [`1.7544`], [`1/20`],
  [*Clean · v2 Sylvester (Ours)*], [*`1.7550`*], [*`1.7499`*], [*`1.8356`*], [*`1.7510`*], [*`1.7540`*], [*`1.7691`*], [*`1.7540`*], [*`0/20`*],
  [2% Noisy · v1 Round 9 (Jordan)], [`4.7006`], [`4.3976`], [`4.5464`], [`9.8304`], [`4.5171`], [`5.5984`], [`4.5464`], [`9/20`],
  [2% Noisy · Round 10B Control], [`3.2715`], [`3.3983`], [`4.6549`], [`3.7359`], [`6.0339`], [`4.2189`], [`3.7359`], [`5/20`],
  [*2% Noisy · v2 Sylvester+SoftLion*], [*`2.4481`*], [*`2.3492`*], [*`2.4226`*], [*`2.4073`*], [*`2.4040`*], [*`2.4062`*], [*`2.4073`*], [*`0/20`*],
)
#text(size: 8.5pt, fill: rgb("#444444"))[
  *Table 2:* 1.91M-parameter character LM on PTB (`0%` autograd). Clean 5-seed SD is `0.0372` BPC (all 5 seeds beat historical 3-epoch Full BPTT `1.8612` BPC). Noisy condition injects `2%` per-tick state noise + `10%` feedback asymmetry during both training and evaluation (clean-eval BPC of noisy-trained models: `2.3997 ± 0.0359` BPC).
]

== Wall 2B: `Batch = 1` Continual Domain Streaming (`A1` $->$ `B` $->$ `A2`, `2%` Noise)

Coupling `Soft-Lion` with a Benna–Fusi two-timescale synaptic anchor $p_("slow")$ (`30,720` streaming tokens across `TinyShakespeare A1` $->$ `PTB B` $->$ `TinyShakespeare A2` at `batch = 1` and `2%` analog noise) yields the first **`5 / 5`-seed positive `A2` re-adaptation gain**:

#table(
  columns: (27%, 10%, 10%, 10%, 13%, 13%, 17%),
  inset: 5pt,
  align: (left, right, right, right, right, right, right),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 4 { rgb("#EEF6F0") } else { white },
  table.header(
    [*Streaming Policy (5-Seed Mean)*], [*A1 pre*], [*B pre*], [*A2 pre*], [*A Forget $arrow.b$*], [*B Forget $arrow.b$*], [*A2 Gain (OFF$-$ON) $arrow.t$*],
  ),
  [v1 Round 9 Plasticity ON], [`4.4072`], [`4.6926`], [`7.4636`], [`+3.3353`], [`+2.6372`], [`-3.1704 BPC`],
  [Round 10B Control ON], [`4.4089`], [`4.2554`], [`5.2960`], [`+1.2882`], [`+0.8021`], [`-1.0338 BPC`],
  [v2 Frozen Control (Plasticity OFF)], [`4.5452`], [`4.5088`], [`4.1434`], [`0.0000`], [`0.0000`], [`0.0000 BPC`],
  [*v2 Sylvester + Benna–Fusi (ON)*], [*`4.5452`*], [*`3.8657`*], [*`3.9967`*], [*`+0.3067`*], [*`+0.0213`*], [*`+0.1468 BPC` (`5/5 > 0`)*],
)
#text(size: 8.5pt, fill: rgb("#444444"))[
  *Table 3:* Per-seed `A2` online gains: S7 `+0.1980`, S8 `+0.0963`, S9 `+0.1813`, S10 `+0.1474`, S11 `+0.1108` (`B` online gain `+0.6431` BPC; held-out validation gains `+0.3035 ± 0.0726` on `A_val` and `+0.9270 ± 0.0244` on `B_val`).
]

= Survival-Tone State Vessels and Epistemic Lineage (Round 20)

== Multi-Timescale $8 times 8$ State Vessels Coupled with Homeostatic Survival Tone

Minimizing sensory prediction error alone suffers from a functional analog of the *dark-room problem* (Friston, 2010; Keramati & Gutkin, 2014): an agent can predict its own trajectory accurately while failing to preserve viability. Conversely, reactive survival signals without an internal multi-timescale state field fail across quiet partially observable intervals. We formalize a zero-autograd `ContinuityNeuralVessel` (`vessel_neural.py`) holding an $8 times 8$ numeric state matrix $V_t in [-1, 1]^(8 times 8)$ (with zero anthropomorphic emotion labels) whose rows span a dendritic retention spectrum $gamma_r = 0.55 + (r / 7)(0.41) in [0.55, 0.96]$. Given context $c_t = tanh(["vec"(V_t); o_t]) in RR^(80)$ preconditioned by a Sylvester-Congruence matrix $M_t^("ctx") in RR^(80 times 80)$, action-conditioned survival-tone readouts $Q_("tone")(a | V_t, o_t) = (W_("tone") c_t)_a$ for neutral actions $a in {A_0, A_1, A_2, A_3}$ update via a local three-factor rule gated by code-computed homeostatic survival tone $tau_t = "clamp"(Delta "resource"_t + Delta "integrity"_t, -1, 1)$:
$ Delta W_("tone") = eta (0.45 + 1.35 |tau_t|) (tau_t - hat(tau)_t) E_t, quad E_t <- 0.20 E_(t-1) + 0.80 e_(a_t) (M_t^("ctx") c_t)^top. $

We test five pre-declared conditions across Seeds `7..11` (`forbid_autograd()` active) in a symmetric dyadic latent-regime environment (`dyadic_vedana_bench.py`) where partner vessels are hidden, the environmental regime $z_t in {0, 1}$ flips every 16 turns, sensory regime pulses appear *only* during the first 2 turns (`step % 16 < 2`, followed by 14 turns of zero-mean Gaussian noise), and repeated actions incur local fatigue (requiring coordinated $A_0 <-> A_1$ in $z=0$ and $A_2 <-> A_3$ in $z=1$).

#table(
  columns: (27%, 17%, 11%, 11%, 11%, 12%, 11%),
  inset: 5.5pt,
  align: (left, right, right, right, right, right, right),
  stroke: 0.5pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 5 { rgb("#EEF6F0") } else { white },
  table.header(
    [*Ablation Condition (5 Seeds)*], [*Survival Turns* \ (max 96)], [*Terminal Fail*], [*Vessel Err* \ (RMSE)], [*Tone Err* \ (MAE)], [*Partner Pred*], [*Viability* \ (AUC)],
  ),
  [`1. random_agent`], [`21.92 ± 1.90`], [`100.0%`], [`0.0000`], [`0.1532`], [`26.17%`], [`0.1468`],
  [`2. vessel_no_tone` ($tau_t equiv 0$)], [`19.08 ± 2.38`], [`100.0%`], [`0.0205`], [`0.1557`], [`25.97%`], [`0.1282`],
  [`3. vessel_random_tone`], [`22.15 ± 4.69`], [`100.0%`], [`0.0292`], [`0.1682`], [`56.57%`], [`0.1527`],
  [`4. no_vessel_survival_tone` ($V_t equiv 0$)], [`71.37 ± 10.80`], [`62.5%`], [`0.0001`], [`0.1463`], [`67.62%`], [`0.9194`],
  [*`5. vessel_survival_tone` (Ours)*], [*`96.00 ± 0.00`*], [*`0.0%`*], [*`0.0099`*], [*`0.0364`*], [*`95.86%`*], [*`2.3629`*],
)
#text(size: 8.5pt, fill: rgb("#444444"))[
  *Table 4:* 5-seed zero-autograd dyadic ablation. Pure state prediction (`vessel_no_tone`) learns low matrix transition error (`0.0205`) yet collapses on `100%` of episodes (`24.98%` same-failure repeat rate). Memoryless survival tone (`no_vessel`) loses latent regime tracking during the 14 quiet steps (`62.5%` failure). Coupling the $8 times 8$ multi-timescale vessel with survival tone achieves **`96.00 / 96` survival across every episode of all 5 seeds** (`0.00%` failure repeat rate).
]

== Code-Owned Content-Addressed Lineage vs. Continuous Associative Fields

When continual agents summarize and overwrite their own memory stores, LLM paraphrase drift compounds into irreversible memory poisoning. In `core_ledger.py`, we separate fast-weight associative navigation (incremental `CS-Delta` $W_("bridge") in RR^(1024 times 1024)$, lifting zero-lexical-overlap 2-hop recall from `26.7%` to `96.7%` without `.zero_()` resets) from a three-tier provenance DAG:
1. **`Absolute` (`depth = 0`, `RawLeafNode`):** Written *exclusively* by deterministic code (`Code No-Paraphrase Rule`): unmodified raw text, `content_sha256`, timestamps, matrix hashes, and verified counts.
2. **`Relative` (`depth = 1`, `direct_field`) & `Mixed` (`depth >= 1`, `source_bundle`):** Separate `SummaryGraphNode`s tracking exact `source_version_hashes` and cumulative `source_leaf_count`.
3. **Non-Destructive Hash Invalidation:** When a dynamic source updates (`v1` $->$ `v2`, changing `content_sha256`), neither `v1` nor its derived `relative`/`mixed` summaries are deleted; derived summaries transition automatically to `invalidated_by_source_change`, preserving full auditability while isolating stale claims (`8 / 8` live constitutional checks passed in `results_round20_core_lineage_eval.json`).

= Related Work, Honest Attribution, and Scaling Boundaries

*Attribution vs. Prior Literature.* Theorem 1 (closing local anti-Hebbian PC whitening into an exact Sylvester congruence) and Theorem 2 (commuting orthogonal left-sketches through Delta-rule right-erasure within a fixed `39,386`-scalar budget) constitute our core mathematical contributions beyond Bellec et al. (2020, _e-prop_), Hinton (2022, _Forward-Forward_), and Malladi et al. (2023, _MeZO_). By contrast, our Round 20 survival-tone vessel and three-tier hash lineage should be understood as _architectural syntheses_ adapting established principles—multi-timescale cascades (Benna & Fusi, 2016), homeostatic three-factor RL (Keramati & Gutkin, 2014), and content-addressed event lineage—onto a zero-autograd Sylvester-preconditioned substrate.

*Honest Scaling Boundaries.* (1) _Monolithic Width Variance ($O(d / r)$):_ At small recurrent width ($d approx 128$), a 16-row sketch captures `12.5%` subspace energy per step; scaling a _monolithic_ dense layer to $d = 4,096$ with fixed $r = 16$ reduces per-step subspace capture to `0.39%`, making offline large-batch GPU pretraining significantly less FLOP-efficient than BPTT (Hooker, 2020). Scaling zero-autograd local learning to $10^8+$ parameters therefore requires tiling many narrow cortical columns ($K$ sparse modules of width $d_("col") = 128$) rather than a single dense matrix, alongside SRAM-local or mixed-signal in-memory substrates. (2) _Recall Seed Variance & Optimizer State:_ While `L = 836` recall improved from `29.74%` to `76.04%`, cross-seed variance remains (`51.82%` on Seed 8 to `91.67%` on Seed 11), and `Benna-Fusi Soft-Lion` maintains 4 local scalars per slow synapse (`m, v, slow, imp`).

= References

#set text(size: 8.8pt)
- Bellec, G., Scherrer, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R., & Maass, W. (2020). A solution to the learning dilemma for recurrent networks of spiking neurons (_e-prop_). _Nature Communications_, 11, 3625.
- Benna, M. K., & Fusi, S. (2016). Computational principles of synaptic memory consolidation. _Nature Neuroscience_, 19(12), 1697–1706.
- Friston, K. (2010). The free-energy principle: a unified brain theory? _Nature Reviews Neuroscience_, 11(2), 127–138.
- Hinton, G. (2022). The Forward-Forward Algorithm: Some preliminary investigations. _arXiv:2212.13345_.
- Hooker, S. (2020). The Hardware Lottery. _Communications of the ACM_, 64(12), 58–65.
- Huh, J. (2026). Gated fast-weight eligibility traces and predictive coding under simulated mixed-signal nonidealities (v1). _Zenodo_, `doi:10.5281/zenodo.25549124`.
- Keramati, M., & Gutkin, B. (2014). Homeostatic reinforcement learning for integrating reward collection and physiological stability. _eLife_, 3, e04811.
- Malladi, S., Gao, T., Nichani, E., Damian, A., Lee, J. D., Chen, D., & Arora, S. (2023). Fine-tuning language models with just forward passes (_MeZO_). _NeurIPS 2023_.
