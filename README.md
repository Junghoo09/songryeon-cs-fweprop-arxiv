# Gated Fast-Weight Eligibility Traces and Predictive Coding under Simulated Mixed-Signal Nonidealities

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25549124.svg)](https://doi.org/10.5281/zenodo.25549124)
[![SWH](https://archive.softwareheritage.org/badge/swh:1:snp:c487ab609391b24f7f9c9cdcaa8e51b0f996a56a/)](https://archive.softwareheritage.org/swh:1:snp:c487ab609391b24f7f9c9cdcaa8e51b0f996a56a;origin=https://github.com/Junghoo09/songryeon-cs-fweprop-arxiv)

**Author:** Junghoo Huh (Independent Researcher)  
**Manuscript:** [`paper/paper_en.pdf`](paper/paper_en.pdf) (English, 13 pp.) · [`paper/paper_ko.pdf`](paper/paper_ko.pdf) (Korean, 13 pp.) · [`paper/paper_bilingual_en_ko.pdf`](paper/paper_bilingual_en_ko.pdf) (Combined, 26 pp.)  
**Permanent DOI (Zenodo / CERN):** [`10.5281/zenodo.25549124`](https://doi.org/10.5281/zenodo.25549124) (Concept DOI: [`10.5281/zenodo.25549123`](https://doi.org/10.5281/zenodo.25549123))

---

## Author's Note — Why This Exists (저자의 말)

나는 이 실험을 왜 밀었냐면 AI의 기억상실증 때문이다.  
AI의 컨텍스트 한도 때문에 장기 맥락이 필요한 요소에 장애가 있기에,  
나는 가성비가 있으므로 하루 종일 계속 돌아가며,  
오랫동안 꾸준히 지속 학습을 할 수 있으며,  
실시간으로 학습하는,  
그런 인공지능을 만들고자 결심했다.  
그러나 나는 곧 기존 GPU는 위의 세 가지 목표를 달성하기 어려운 하드웨어라고 판단을 내렸고,  
차세대 뉴로모픽, 아날로그 칩의 필요성을 절감하여,  
차세대 반도체의 성장과 **연속성 지능(Continuity Intelligence)**이라는 차세대 인공지능의 탄생을 위해,  
원리적으로 어디까지 가능한지 AI를 굴려서 실험을 했다.  
(여기서 연속성 지능은 LLM급 성능과 규모를 가지지 않는다. 연속성 지능은 사람 대신 에이전트(LLM) 오케스트라를 실행하는 것을 당장의 중기 목표로 한다.)  
난 이 레포가 뭔지 모른다.  
겉부분도 제대로 모른다.  
그러나 나는 내가 무엇을 하고자 하여 이 레포를 올리기 위해 토큰을 태웠는지는 안다.  
AI들은 자꾸 장기 비전은 허풍이라며 빼라고 극구 말렸지만,  
이 글이 없다면 도대체 이 난해한 코드와 수식을 어디에 쓸지 알아먹는 데 얼마나 어렵겠나?  
나는 지금 학력이 중졸이다.  
가진 건 개똥철학, GPU, 토큰이니  
이 말을 공개한다.

---

I pushed this experiment forward because of AI's amnesia.  
Because context window limits cripple anything requiring long-horizon continuity,  
I set out to build an AI that is:  
cost-effective enough to stay running all day,  
capable of steady continual learning over long periods, and  
capable of learning in real time.  
However, I soon judged that conventional GPUs are ill-suited to achieve those three goals together,  
and felt the acute need for next-generation neuromorphic and analog chips.  
For the growth of next-generation semiconductors and the birth of a next-generation AI—**Continuity Intelligence**—  
I drove AI systems to test just how far the underlying principles can go.  
(Here, Continuity Intelligence is not meant to match the scale or raw capability of an LLM. Its immediate medium-term goal is to run an orchestra of LLM agents in place of a human.)  
I do not understand the internals of this repository.  
I barely even understand its surface.  
Yet I know exactly *what* I set out to accomplish and *why* I burned tokens to put this repository into the world.  
The AI models kept insisting I strip out any long-term vision as "hype,"  
but without these words, how hard would it be for anyone to figure out what all this dense code and math is actually *for*?  
My formal education right now stops at middle school.  
What I have is my own rough philosophy, GPUs, and tokens—  
so I make these words public.

> 무삭제 원문 (Unedited Korean original): [`AUTHOR_NOTE_RAW_KO.md`](AUTHOR_NOTE_RAW_KO.md)

---

## Overview

This repository contains the manuscript, locked evaluation harnesses, local-learning solvers, and aggregated five-seed experimental records investigating online credit assignment in gated fast-weight memories and the sensitivity of spatial predictive coding (PC) and switched-capacitor eligibility traces to simulated mixed-signal errors.

All local parameter updates run with reverse-mode automatic differentiation disabled (`forbid_autograd()`). Automatic differentiation is used only for exact FP64 gradient diagnostics, backpropagation-through-time (BPTT) baselines, and the isolated recursive least-squares (RLS) query control.

### Summary of Findings

- **Intermediate-query hints and gate eligibility traces (§6.1):** In the preliminary length-512 associative recall generator, the final query key reappeared in intermediate queries in 95.3% (1,830 / 1,920) of episodes; masking those target answers reduced recall from 87.66% to 25.93% (88.18% when masking other keys). Retraining on a no-hint variant (0 / 1,920 target repetitions) yielded 54.8% mean recall with gate eligibility traces versus 24.9% without them.
- **Compressed key eligibility trace vs. recent-write buffer (§6.2):** On overloaded length-836 sequences without intermediate queries, a compressed rank-one key trace ($M_k$, 39,386 listed state scalars/sample; 29.5% fewer than Recent-16's 55,898) started with lower cosine alignment to exact BPTT key gradients than Recent-16 (0.689 vs. 0.777) but reversed by step 900 on each method's trained trajectory (0.767 vs. 0.263; distant $>64$-step gradient share 5.8% $\to$ 72.3%). Five-seed mean recall at length 836 was 29.6% ($M_k$), 26.1% (Recent-16), and 82.6% (full BPTT).
- **Spatial predictive coding under state noise (§6.3):** In a 1.91M-parameter character model using one-step key updates and 10% feedback mismatch, single-phase 24-tick standard PC collapsed to predicting space tokens (91.83%) at 2% state noise. Under an equal 48-tick budget, two-phase Bregman PC ($\beta = 0.20$) with Adam achieved 2.927 validation BPC (40.14% accuracy, 0/5 failures).
- **Language modeling, quantization, and behavioral trace simulation (§6.4, §7):** On Penn Treebank, local learning achieved lower test BPC than BPTT across all five seeds at epochs 1 and 2, while epoch-3 all-seed mean favored BPTT (1.938 vs. 1.861 BPC due to a late spike on seed 9). Behavioral switched-capacitor recurrence models ($1\text{ unit} = 100\text{ mV}$, $50\text{ ns}$ cycle) show that zero-mean $\sqrt{k_{\mathrm{B}}T/C}$ thermal noise grows as $1/\sqrt{1-a^2}$, whereas persistent per-cycle offsets accumulate as $1/(1-a)$, motivating digital storage or offset cancellation for long-lived traces ($a \ge 0.995$).

---

## 개요 (Korean Summary)

**논문 제목:** 혼합신호 비이상 조건을 모사한 환경에서 게이트형 빠른 기억의 적격 흔적과 예측 부호화  
**저자:** 허정후 (Junghoo Huh, 독립 연구자)

본 저장소는 게이트형 빠른 기억의 순방향 적격 흔적(eligibility trace) 기반 시간축 신용 할당과, 모의 혼합신호 비이상 조건(상태 잡음, 피드백 불일치, 스위치드 커패시터 누설 및 반복 오프셋)이 국소 학습에 미치는 영향을 평가한 논문 및 재현 코드(`총 787건`: 예비 평가 `Round 8.5` 301건 + 본 평가 `Round 9` 486건)를 포함한다.

---

## Repository Structure

```text
.
├── paper/
│   ├── paper_en.pdf                         # English manuscript (pp. 1–13, incl. Appendices A–C)
│   ├── paper_ko.pdf                         # Korean manuscript (pp. 1–13, incl. Appendices A–C)
│   ├── paper_bilingual_en_ko.pdf            # Combined English + Korean edition (26 pp.)
│   └── spice/
│       ├── trace_cell_e1wa_50ns.cir         # Reference 50 ns switched-capacitor ngspice netlist
│       └── SPICE_VERIFICATION_GUIDE_KO.md   # Single-cell transient verification notes
├── round9_why_locked.py                     # Main evaluation harness (Round 9, 486 jobs)
├── round9_why_locked.sha256                 # SHA-256 lockfile for Round 9 harness
├── solver_round9.py                         # Main local-learning solver & behavioral trace model
├── arxiv_suite_locked.py                    # Preliminary evaluation harness (Round 8.5, 301 jobs)
├── arxiv_suite_locked.sha256                # SHA-256 lockfile for Round 8.5 harness
├── solver_round8.py                         # Preliminary Round 8.5 solver
├── benchmark_locked.py                      # Base Round 8 evaluation harness
├── benchmark_locked.sha256                  # SHA-256 lockfile for base Round 8 harness
├── prepare_datasets.py                      # Dataset preparation & SHA-256 verification
├── data_arxiv/
│   └── ptb_manifest.json                    # Dataset split hashes (TinyShakespeare, PTB)
├── results/
│   ├── results_round9_why_locked.json       # Aggregated 5-seed metrics for all 486 Round 9 jobs
│   ├── results_arxiv_5seed_locked.json      # Aggregated 5-seed metrics for all 301 Round 8.5 jobs
│   ├── results_round8_5_locked.json         # Preliminary Round 8.5 snapshot
│   └── spice_cell_waveforms_r9.json         # Behavioral & single-cell reference voltage traces
├── docs/
│   ├── ROUND9_SOLVER_SPEC.md                # Evaluator–solver interface contract (Round 9)
│   ├── ARXIV_SOLVER_SPEC.md                 # Evaluator–solver interface contract (Round 8.5)
│   └── SOLVER_SPEC.md                       # Base Round 8 interface contract
├── logs/                                    # Worker execution logs
├── AUTHOR_NOTE_RAW_KO.md                    # Unedited Korean original of Author's Note
├── CITATION.cff                             # GitHub & Zenodo DOI citation metadata
├── SHA256SUMS.txt                           # Full repository SHA-256 manifest
└── LICENSE                                  # MIT (code) / CC BY 4.0 (manuscript)
```

---

## Reproducibility & Verification

### 1. Verify Locked Code and Result Hashes

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `round9_why_locked.py` | Main evaluator (486 jobs) | `31d97e456da38d844e03a3928f94935ab1deb18da86513afe487b40a975fdf14` |
| `solver_round9.py` | Main solver (Round 9) | `82440462c90ae35aa5eb934772219dfac36d122c5e31aa042b2cb23f3fbd419b` |
| `results/results_round9_why_locked.json` | Main 5-seed results | `3d5b5350fa240deb7d36ed376ed2b138a997f38484918fb06e1b208148caf93f` |
| `results/spice_cell_waveforms_r9.json` | Reference trace waveforms | `94e7efed38e5a73f6279797a334805c3d4f4ca876d1a3bd38bcf361aa668cba1` |
| `arxiv_suite_locked.py` | Preliminary evaluator (301 jobs) | `93230c5b8d81d884b1939a0993241ddb069dd443e7a3bc1fe62d0b6aa20bd672` |
| `solver_round8.py` | Preliminary solver (Round 8.5) | `53537019dfcb88319f1e875900843f16f2a0ac2cd4559a0283af1ebebe782915` |
| `results/results_arxiv_5seed_locked.json` | Preliminary 5-seed results | `3ce7a6997af1aacd769d6a9752faab6436c9809d8ad5b1b73ea405217d466f5b` |

```bash
sha256sum -c round9_why_locked.sha256
sha256sum -c arxiv_suite_locked.sha256
```

### 2. Run Smoke and Full Evaluation Suites

Requirements: Python 3.10+, PyTorch 2.x (CUDA recommended for full suite), NumPy.

```bash
python prepare_datasets.py

# Smoke test (33 jobs)
python round9_why_locked.py --solver solver_round9.py --data-dir data_arxiv --out-dir r9_smoke --mode smoke --gpus 0

# Full 5-seed Round 9 suite (486 jobs)
python round9_why_locked.py --solver solver_round9.py --data-dir data_arxiv --out-dir r9_full --mode full --gpus 0

# Preliminary Round 8.5 suite (301 jobs)
python arxiv_suite_locked.py --solver solver_round8.py --data-dir data_arxiv --out-dir r85_full --mode full --gpus 0

# Optional: Single-cell 50 ns switched-capacitor transient verification
ngspice -b paper/spice/trace_cell_e1wa_50ns.cir
```

---

## Author Contribution and AI Assistance

Junghoo Huh directed problem formulation, hardware constraints, benchmark auditing and separation of solver and evaluator. AI assistants contributed to derivations, implementation, evaluation code, numerical checks, translation and manuscript preparation.

## Citation

```bibtex
@misc{huh2026gated,
  author       = {Junghoo Huh},
  title        = {Gated Fast-Weight Eligibility Traces and Predictive Coding under Simulated Mixed-Signal Nonidealities},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25549124},
  url          = {https://doi.org/10.5281/zenodo.25549124},
  howpublished = {\url{https://github.com/Junghoo09/songryeon-cs-fweprop-arxiv}}
}
```

## License

- **Source code and evaluation scripts:** [MIT License](LICENSE)
- **Manuscript PDFs (`paper/*.pdf`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
