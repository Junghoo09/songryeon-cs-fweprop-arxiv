#set page(
  paper: "a4",
  margin: (top: 13mm, bottom: 14mm, left: 13.5mm, right: 13.5mm),
  footer: context [
    #set text(font: "Malgun Gothic", size: 7.5pt, fill: rgb("#5c635d"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cfc8b8"))
    #v(2pt)
    #grid(
      columns: (1fr, auto),
      [송련(松鍊) Round 26 (제5캠프) 기술 백서: 단일 상주 개체(B=1) 비용 분해, 정리 R26-1·2 삼중 무근사 RTRL 및 선행연구 한계 규명 · 허정후 (2026-12-28)],
      [#counter(page).display("1 / 1", both: true)]
    )
  ]
)

#set text(
  font: ("Malgun Gothic", "Segoe UI"),
  size: 8.55pt,
  fill: rgb("#1a211b"),
  lang: "ko"
)

#set par(
  leading: 0.54em,
  justify: true
)

#show heading.where(level: 1): it => block(
  above: 8.5pt,
  below: 4pt,
  breakable: false,
  grid(
    columns: (3.5pt, 1fr),
    column-gutter: 6.5pt,
    rect(width: 3.5pt, height: 12pt, fill: rgb("#0f766e"), radius: 1pt),
    align(horizon, text(size: 10.3pt, weight: "bold", fill: rgb("#132a28"), it.body))
  )
)

#let chip(body) = box(
  fill: rgb("#eef6f5"),
  stroke: 0.4pt + rgb("#b9d8d4"),
  inset: (x: 3pt, y: 0.8pt),
  outset: (y: 1.1pt),
  radius: 2pt,
  text(font: ("Consolas", "Malgun Gothic"), size: 7.7pt, fill: rgb("#0f5e58"), body)
)

#block(
  width: 100%,
  fill: rgb("#f6fbfa"),
  stroke: 0.8pt + rgb("#0f766e"),
  radius: 4pt,
  inset: (x: 10.5pt, y: 8pt),
  [
    #text(size: 7.7pt, weight: "bold", fill: rgb("#7c3aed"))[SONGRYEON RESEARCH MONOGRAPH · ROUND 26 (CAMP 5): EXISTENCE PROOF, PRIOR-ART BOUNDARY & ADVERSARIAL AUDIT]
    #v(2pt)
    #text(size: 12.1pt, weight: "bold", fill: rgb("#102624"))[단일 상주 개체(#chip[B = 1]) 추론-학습 격차 압축(#chip[2.59x VRAM · 2.70B On-16GiB]), 창 융합 열쇠·게이트 순방향 RTRL(#chip[Theorems R26-1 & R26-2]) 유도 및 #chip[Online LRU] · #chip[Checkpointing BPTT] 대비 존재 영역 규명]
    #v(2pt)
    #text(size: 8.0pt, fill: rgb("#3c463e"))[
      저자: 허정후 (송련 연구소) · 문제 정의 및 적대적 비평: 여백(Codex) & 먹빛 · 연산 검증: RTX 5080 (NVML 40Hz) · 일자: 2026-12-28 · 독립 적대적 감사: 6 / 6 완료
    ]
  ]
)

#v(3pt)

#block(
  width: 100%,
  fill: rgb("#eef7f6"),
  stroke: (left: 3pt + rgb("#0f766e"), rest: 0.4pt + rgb("#b5dad5")),
  inset: (x: 9pt, y: 6pt),
  radius: (right: 3pt),
  [
    #text(weight: "bold", fill: rgb("#0f766e"))[초록 (Executive Summary)] — 본 백서는 오프라인 언어모델 체급 경쟁(`R22~R25`)을 종료하고 최초의 연구 목표(*제한된 물리 메모리·에너지 안에서 과거 원문 재생 없이 평생 학습하며 살아가는 연속성 지능*)로 복귀하여 송련의 실제 존재 이유와 구조적 한계를 규명한다. 첫째(#chip[3B 검증]), `92.98M` 모델의 단일 상주 개체(`B = 1, W = 64`) 실측에서 확률적 반올림 `BF16` 마스터·층별 즉시 갱신 `Lion`·무한 순방향 RTRL을 결합한 #chip[SongRyeon R26 UltraSlim] 은 온라인 학습 피크 VRAM을 *663.83 MiB*(`BF16` 추론 `256.46 MiB`의 *2.59배*, `FP32` 추론 `434.08 MiB`의 *1.53배*)로 압축하고 `L = 64 -> 65,536` 전 구간에서 바이트 불변을 유지하여, 동일 메모리(`L = 8,192`) 상시 학습 최대 체급을 `4 GiB` 엣지에서 *6.38억(638M)*(`Checkpointing BPTT` `93M`의 `6.9배`), `16 GiB` `RTX 5080`에서 *27.0억(2.70B)*(`Checkpointing BPTT` `638M`의 `4.2배`, `Full BPTT` `23.4M`의 `115배`)까지 확장했다(단, `B = 1` 토큰당 학습 에너지는 `277.9 mJ/tok`으로 `TBPTT-64` `139.3 mJ/tok`의 `2.0배`). 둘째(#chip[3A·4 검증]), 가혹한 비분절 연속 스트림 지연 신용 할당 시험을 통해 기존 `R23B~R25`의 1-계수 평균 게이트 흔적(`Eb * Xb`)이 청크 내 잡음 평균화로 실제 게이트 기울기와 직교(*코사인 -0.0189*)하던 치명적 결함을 적발하고, 이를 닫힌해로 해결한 *정리 R26-1*(복소 열쇠·위상 RTRL, `FP64` 오차 *3.55e-15 / 4.00e-15*) 및 *정리 R26-2*(특징별 곱셈 게이트 RTRL, `FP64` 오차 *5.00e-16*)를 유도했다. 이로써 `Δ = 256` 비분절 지연 과제에서 원문 재생 `0 바이트`로 *99.93%*(`Regime I`) 및 *82.25%*(`Regime II` 덮어쓰기, `Checkpointing BPTT` `85.18%`에 근접·`1.67배` 고속)를 달성하며 최강 선행연구 #chip[Online LRU (Zucchet 2023)] (`12.96% / 12.98%`), `Stateful TBPTT-64` (`13.50% / 12.78%`), `R25` (`13.97% / 13.55%`)를 압도했다. 셋째(#chip[5B 검증]), `16`턴 주기 지휘 실험에서 여백 `03`의 모방 역설(`Reset-16` 코사인 `0.9243` > `Carry-16` `0.9212`)을 재현함과 동시에 장기 지휘 성공률을 `40.22%`(`TBPTT-16`) -> *95.09%*(근시안 함정 극복률 *92.09%*)로 끌어올렸다.
  ]
)

= 1. 정리 R26-1 & R26-2: 2D 비가환 복소 WY 고속가중치의 열쇠·위상·곱셈 게이트 무근사 순방향 RTRL

2D 복소 하우스홀더 고속가중치 $S_t = lambda S_(t-1) (I - beta_t k_t k_t^H) + beta_t v_t k_t^H in CC^(d_k times d_k)$의 `64`토큰 청크 WY 표현 $(I_C + L_S) U_("err") = V_c - (lambda^("pow1") dot.o K_c) S_("prev")^T$에서, `R25`는 `Wv`(`Z_v`)만 무근사였고 `Wk, Wphs`는 창 경계에서 절단되었으며 `Wbeta`는 `Eb * Xb` 청크 평균 분리에 의해 희소 신호의 `98%`를 상쇄(*코사인 -0.0189*)하고 있었다. 좌측 직교 아다마르 스케치 $U_("sk") in RR^(m times d_k)$ ($EE[U_("sk")^T U_("sk")] = I_(d_k)$, $m = d_k$ 시 결정론적 무근사)와 우측 유효 커널 $W_("eff") = T_("inv")^T (lambda^("end") dot.o beta dot.o overline(K_c))$, 타일 전파자 $A_c = lambda_C I - (lambda^("pow1") dot.o K_c)^T W_("eff")$를 재활용하면 추가 삼각 역행렬 풀이 `0회`로 다음 두 정리가 성립한다:
+ *정리 R26-1 (창 융합 열쇠 `Wk` · 위상 `Wphs` 행렬 순방향 RTRL)*: 청크 내부 직전 상태 연산자 $P_t = lambda_t^("pow1") U_("sk") S_("prev") + ((L_("strict") dot.o beta_("row")) (U_("err") U_("sk")^T times.o overline(K_c)))_t$ 및 접미 전파 연산자 $R_t = w_t I - beta_t (L_("strict")^T (K_c times.o W_("eff")))_t$를 정의하면, 정규화 야코비안 $J_(k, t)$를 거친 창 전체 민감도 갱신이 단일 행렬곱 $E_(k, "new") = E_(k, "prev") A_("suf") + X_("win")^T Omega_k$로 닫힌다 (`FP64` 전역 역전파 대비 오차: *gWk 3.55e-15*, *gWphs 4.00e-15*; `m=4` 50% 압축 시 256회 평균 코사인 *0.998487*; `Z_v`와 동일 크기인 경량 등방 흔적 `M_k` 단일 코사인 *0.5433*).
+ *정리 R26-2 (창 융합 특징별 곱셈 게이트 `Wbeta` 무근사 순방향 RTRL)*: 청크 내 개별 시점 게이트 미분은 정확히 계수-1 외적 $partial S_("end") \/ partial beta_t = U_("err", t) q_(beta, t)^T$ ($q_(beta, c) := lambda^("end") dot.o overline(K_c) - (L_("strict") dot.o K_c K_c^H)^T W_("eff") in CC^(C times d_k)$)이며, 따라서 시점별 입력 $x_t$와 분리 없이 $E_(W_beta, "new") = E_(W_beta, "prev") A_("suf") + X_("win")^T ("diag"(dot(beta)) (U_("err") U_("sk")^T times.o q_(beta, "prop")))$ 단일 `bmm`으로 갱신된다 (`FP64` 오차: *gWbeta 5.00e-16*, *gbbeta 8.33e-17*). 대조군인 #chip[Online LRU (Zucchet, NeurIPS 2023)] 청크 병렬 순방향 RTRL 역시 `FP64` 오차 *4.83e-13*으로 동등 검증되었다.

= 2. 실험 5A-1 (질문 3B): 단일 상주 개체(B = 1) 추론 대 온라인 학습 비용·전력·최대 체급 실측

`RTX 5080` NVML `40Hz` 전력 센서 적분(유휴 전력 `33.35 W`) 및 `92,984,448` 파라미터(`8L, d=1024, dk=64, B=1, W=64`) 기준 텐서별 메모리·에너지 분해는 다음과 같다.

#v(1.5pt)
#table(
  columns: (2.25fr, 0.78fr, 0.75fr, 0.82fr, 0.75fr, 0.75fr, 0.90fr, 0.82fr, 0.92fr),
  inset: (x: 3pt, y: 3.2pt),
  align: (left, center, center, center, center, center, center, center, center),
  stroke: 0.4pt + rgb("#b9cbc8"),
  fill: (_, row) => if row == 0 { rgb("#dcebe9") } else if row == 3 { rgb("#dff4ef") } else if row == 4 { rgb("#eefaf7") } else { rgb("#fcfefe") },
  [*운용 모드 (`92.98M`, `B=1, W=64`)*], [*가중치*], [*RTRL 흔적*], [*옵티마이저*], [*영구 기울기*], [*피크 VRAM*], [*BF16 추론비*], [*지연시간*], [*총 에너지*],
  [`Infer BF16` (고속가중치 추론 전용)], [`177.4 MiB`], [`0.0`], [`0.0`], [`0.0`], [`256.46 MiB`], [`1.00x`], [`0.713 ms/t`], [`34.00 mJ/t`],
  [`Infer FP32` (고속가중치 추론 전용)], [`354.7 MiB`], [`0.0`], [`0.0`], [`0.0`], [`434.08 MiB`], [`1.69x`], [`0.729 ms/t`], [`37.51 mJ/t`],
  [*`SongRyeon R26 UltraSlim` (BF16-SR+Lion)*], [*`177.4 MiB`*], [*`49.8 MiB`*], [*`177.4 MiB`*], [*`0.0 MiB`*], [*`663.83 MiB`*], [*`2.59x` (`1.53x` FP32)*], [`4.770 ms/t`], [`277.91 mJ/t`],
  [*`SongRyeon R26 Slim` (FP32+Lion)*], [`354.7 MiB`], [`99.5 MiB`], [`177.4 MiB`], [`0.0 MiB`], [*`836.98 MiB`*], [*`3.26x` (`1.93x` FP32)*], [`4.102 ms/t`], [`238.94 mJ/t`],
  [`SongRyeon R25 Online` (FP32+AdamW)], [`354.7 MiB`], [`51.5 MiB`], [`709.4 MiB`], [`354.7 MiB`], [`1,605.95 MiB`], [`6.26x`], [`3.569 ms/t`], [`206.81 mJ/t`],
  [`Stateful TBPTT-64 MP` (`>64` 학습 불가)], [`354.7 MiB`], [`0.0`], [`709.4 MiB`], [`354.7 MiB`], [`1,839.45 MiB`], [`7.17x`], [*`2.148 ms/t`*], [*`139.28 mJ/t`*],
)
#v(2pt)

+ *실제 `enwik8` 단일 스트림(`B=1`) 온라인 적응 및 체급 사다리(`L = 8,192`)*: 부호 크기 무편향 확률적 반올림(`BF16-SR`)을 적용한 `R26 UltraSlim`은 `23.42M` `enwik8` 실시간 스트리밍에서 `+0.8499 BPB` 개선(`FP32` 마스터 `+0.8635 BPB`와 동등; 동결 추론 `-0.1353 BPB`)을 확인했다. `93.0M` 시퀀스 확장(`L = 64 -> 65,536`)에서 혼합정밀 `Full BPTT`는 `L >= 4,096`에서 `16 GiB` OOM으로 붕괴하고 계층형 `64`토큰 `Checkpointing BPTT`도 `2D` 고속가중치 체크포인트 누적으로 `L = 65,536`에서 *8,325.07 MiB*(`12.5배`)까지 증가한 반면, `R26 UltraSlim`은 *663.9 MiB*(`직접 초기화 631.8 MiB`) 상수를 유지했다. 이에 따라 `L = 8,192` 상시 학습 가능 최대 모델 규모는 *`4 GiB` 엣지에서 `637.9M`*(`Checkpointing BPTT` `93.0M`, `Full BPTT` `0`), *`16 GiB` 워크스테이션에서 `2,705.0M (2.70B)`*(`Checkpointing BPTT` `637.9M`, `Full BPTT` `23.4M`)로 실측되었다. 반면 *공학적 약점*으로 `B = 1` 커스텀 순방향 RTRL 커널의 토큰당 시간·전력은 `TBPTT-64` 대비 `1.9~2.2배` 더 소요된다(초당 `210~244`토큰 실시간 처리).

#figure(
  image("../assets/fig12_r26_b1_cost_and_scale_ladder.png", width: 100%),
  caption: [A: `93.0M`(`B=1`) 텐서별 VRAM 및 NVML 에너지 분해. B: 인과 거리 `L = 64..65,536` 메모리 스케일링. C: `4 GiB / 16 GiB` 예산 내 최대 추론·온라인 학습 가능 모델 체급 사다리(`23.4M .. 3.96B`).]
)

= 3. 실험 5A-2 & 5B (질문 3A·3C·4): 비분절 지연 신용 할당 전면전 및 모방 대 기능적 의지 분리

과거 원문 재생과 `event_id` 북마크가 금지된 비분절 연속 스트림(`W = 64`, 5시드 `101..105`, 우연 확률 `12.5%`)에서 8종 경쟁 알고리즘을 두 영역(Regime I: `98%` 배경 잡음 속 지연 게이트 통합, Regime II: 미지 회전 부분공간 6개 엔티티 다중 덮어쓰기)에 걸쳐 정면 대조한 결과는 다음과 같다.

#v(1.5pt)
#table(
  columns: (2.20fr, 0.72fr, 0.88fr, 0.88fr, 0.88fr, 0.96fr, 0.88fr, 0.88fr, 0.88fr),
  inset: (x: 2.8pt, y: 3.1pt),
  align: (left, center, center, center, center, center, center, center, center),
  stroke: 0.4pt + rgb("#b9cbc8"),
  fill: (_, row) => if row == 0 { rgb("#dcebe9") } else if row == 6 { rgb("#eefaf7") } else if row == 7 { rgb("#dff4ef") } else if row == 8 { rgb("#ede9fe") } else { rgb("#fcfefe") },
  [*알고리즘 (5시드 평균 ± 표준편차)*], [*원문 재생*], [*Reg-I Δ=64*], [*Reg-I Δ=256*], [*Reg-I Δ=1024*], [*심층크로노 1024*], [*Reg-I 4k/16k*], [*Reg-II Δ=64*], [*Reg-II Δ=256*],
  [`Frozen Fast-Weight (TTT)`], [`금지`], [`18.58±4.2`], [`13.71±1.3`], [`13.58±2.2`], [`—`], [`9.2 / 15.3`], [`15.52±1.3`], [`11.90±1.6`],
  [`Stateful TBPTT-64 (Mixed-Prec)`], [`금지`], [`20.56±7.5`], [`13.50±1.2`], [`12.04±4.1`], [`13.03±2.9`], [`9.7 / 11.8`], [`99.98±0.0`], [`12.78±1.6`],
  [`Reversible RNN (MacKay 2018)`], [`입력보관`], [`12.75±0.4`], [`12.77±2.0`], [`10.29±1.0`], [`—`], [`11.5 / 11.8`], [`12.36±0.2`], [`13.82±1.4`],
  [`Online LRU (Zucchet NeurIPS'23)`], [`금지`], [`20.64±1.3`], [`12.96±0.6`], [`11.15±3.1`], [`12.33±2.9`], [`8.6 / 10.6`], [`39.93±1.4`], [`12.98±1.5`],
  [`SongRyeon R25 (기존 Xb 게이트)`], [`금지`], [`34.56±6.8`], [`13.97±1.2`], [`12.17±2.3`], [`14.96±0.6`], [`9.7 / 11.2`], [`100.0±0.0`], [`13.55±2.6`],
  [*`SongRyeon R26-Mk` (+2.1 MiB 경량)*], [*`금지`*], [*`100.0±0.0`*], [*`83.06±26.0`*], [`12.17±2.9`], [`—`], [`11.2 / 11.8`], [*`99.97±0.1`*], [*`56.65±29.2`*],
  [*`SongRyeon R26-Exact` (정리 R26-1·2)*], [*`금지`*], [*`100.0±0.0`*], [*`99.93±0.2`*], [`12.43±3.6`], [*`44.68±23.9`*], [`10.2 / 12.4`], [*`99.98±0.0`*], [*`82.25±23.3`*],
  [`Checkpointing BPTT (재생 오라클)`], [`허용`], [`100.0±0.0`], [`80.80±34.2`], [`12.42±3.3`], [`12.33±1.9*`], [`11.7 / 9.8`], [`100.0±0.0`], [*`85.18±8.6`*],
)
#v(2pt)

#figure(
  image("../assets/fig13_r26_delayed_credit_and_orchestra.png", width: 100%),
  caption: [A·B: 비분절 지연 신용 할당(`Regime I` 및 `Regime II` 덮어쓰기) 8종 대조. C: `16`턴 주기 오케스트라 모방 코사인 대 장기 지휘 성공률(`1,152`턴 콜드스타트 및 `6,400`턴 연속 생애).]
)

+ *존재 영역과 한계의 정직한 경계선 (독립 감사 7대 한계 반영)*: ① *송련이 승리하는 고유 영역*은 원문 재생이 금지된 연속 스트림에서 곱셈 게이트(`Wbeta`)와 2D 덮어쓰기 열쇠(`Wk`)를 창 경계 너머(`Δ = 64 ~ 1,024`, 심층 크로노 `800`창 프로브 3시드 평균 *44.68%*, 최대 *64.21%*; `*`주: 해당 프로브의 `Checkpointing BPTT`는 시간 제어를 위해 `stride=5`[`160`회 vs `R26` `800`회 갱신]로 실행되어 안장점 탈출 전 종료됨; `Reversible RNN` 2~3시드·`16k Ckpt` 3시드, 나머지 본표 5시드)로 온라인 교정하는 영역이다. 1층 #chip[Online LRU] 의 `Regime I` 저조(`20.64%`)는 RTRL 오차가 아닌 입력 곱셈 게이트 부재(선형 LTI 잡음 적분) 때문이며, `Regime II`(`39.93%`)에서는 2D 열쇠 선택 소거($I - beta k k^H$) 부재가 겹친다. `Reversible RNN`은 망각($gamma = 0.98$) 시 `L = 1,024` 역산 오차가 *7.01e7*로 폭발한다. ② *물리·공학적 한계*: `Δ >= 4,096 ~ 16,384`에서는 고유값 감쇠($|lambda|^(16384) approx 0.0039$)와 사건 희소성으로 모든 모델이 우연 수준(`~12.5%`)으로 수렴하며, `5B` 오케스트라 역시 `1,152`턴 콜드스타트 구간에서는 *29.24%*(`Carry-16` 모방 `40.09%` 열세)에 머물다 `6,400`턴 연속 생애(`4,800..6,400`턴)에서 *95.09% ± 6.07%*(함정 극복 *92.09%*)로 창발한다. 또한 무스케치 `E_k`(`O(d_k^3 d)`)는 대구모 확장이 불가하여 `R26-A` 체급 사다리(`2.70B`)는 `O(d^2)` 경량 `M_k` 흔적(`49.8 MiB`; 여기에 `m=4` `정리 R26-2` 게이트 흔적 추가 시 `93M` 기준 `+64 MiB`)을 사용했으며, `3C` 물리 분석(`L=4,096`)에서 광학 `FFM + Checkpointing`(`Xue 2024`)은 토큰당 에너지는 *0.0208 mJ/tok*으로 가장 낮으나 외부 시간 이력 DRAM이 `384 MB`($O(L)$)로 무한 증가하는 반면 혼합신호 *Track 2*(`0.0751 mJ/tok`)와 디지털 *Track 1*은 시간 이력 외부 DRAM을 영구히 *0.0 MB*로 제거한다.
