#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 15mm, left: 14mm, right: 14mm),
  footer: context [
    #set text(font: "Malgun Gothic", size: 7.6pt, fill: rgb("#5c635d"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cfc8b8"))
    #v(2pt)
    #grid(
      columns: (1fr, auto),
      [송련(松鍊) Round 23 기술 백서: O(1) 무한 문맥 순방향 RTRL 장문맥 역전 및 enwik8 90MB 완주 · 허정후 (2026-12-28)],
      [#counter(page).display("1 / 1", both: true)]
    )
  ]
)

#set text(
  font: ("Malgun Gothic", "Segoe UI"),
  size: 8.85pt,
  fill: rgb("#1a211b"),
  lang: "ko"
)

#set par(
  leading: 0.58em,
  justify: true
)

#show heading.where(level: 1): it => block(
  above: 9.5pt,
  below: 5pt,
  breakable: false,
  grid(
    columns: (3.5pt, 1fr),
    column-gutter: 6.5pt,
    rect(width: 3.5pt, height: 12.5pt, fill: rgb("#1e5631"), radius: 1pt),
    align(horizon, text(size: 10.8pt, weight: "bold", fill: rgb("#16281b"), it.body))
  )
)

#show heading.where(level: 2): it => block(
  above: 7pt,
  below: 3.5pt,
  breakable: false,
  text(size: 9.4pt, weight: "bold", fill: rgb("#23482e"), it.body)
)

#let chip(body) = box(
  fill: rgb("#f3efe6"),
  stroke: 0.4pt + rgb("#d8d0c0"),
  inset: (x: 3.2pt, y: 0.9pt),
  outset: (y: 1.2pt),
  radius: 2pt,
  text(font: ("Consolas", "Malgun Gothic"), size: 8.0pt, fill: rgb("#1e5631"), body)
)

#block(
  width: 100%,
  fill: rgb("#faf7f0"),
  stroke: 0.8pt + rgb("#1e5631"),
  radius: 4pt,
  inset: (x: 11pt, y: 9pt),
  [
    #text(size: 8.0pt, weight: "bold", fill: rgb("#c85a32"))[SONGRYEON RESEARCH MONOGRAPH · ROUND 23 (CAMP 2 OVERNIGHT) FINAL ARCHIVE]
    #v(2.5pt)
    #text(size: 13.2pt, weight: "bold", fill: rgb("#142418"))[O(1) 무한 문맥 순방향 RTRL에 의한 절단 역전파(#chip[TBPTT]) 장문맥 역전과 Hutter Prize #chip[enwik8] 9,000만 바이트 무역전파(#chip[0% Autograd]) 완주]
    #v(2.5pt)
    #text(size: 8.3pt, fill: rgb("#3c463e"))[
      저자: 허정후 (송련 연구소) · 연산 검증: NVIDIA GeForce RTX 5080 (16GB GDDR7) · 아카이브: Atlas · 일자: 2026-12-28 · 독립 적대적 감사: 6 / 6 PASS
    ]
  ]
)

#v(4pt)

#block(
  width: 100%,
  fill: rgb("#f2f7f3"),
  stroke: (left: 3pt + rgb("#1e5631"), rest: 0.4pt + rgb("#bdd0c2")),
  inset: (x: 9.5pt, y: 7pt),
  radius: (right: 3pt),
  [
    #text(weight: "bold", fill: rgb("#1e5631"))[초록 (Executive Summary)] — 본 백서는 오차역전파(#chip[Autograd])를 단 #chip[0.00%]도 사용하지 않는 송련(#chip[SongRyeon]) 아키텍처의 제2캠프 돌파 결과를 기록한다. 첫째, 복소 고유값 감쇠 하의 고속가중치 행렬 인수분해($S_t = W_v Z_t$, 오차 $9.44 times 10^(-16)$)와 삼각 역행렬 재활용 게이트 순방향 RTRL(수치미분 오차 $3.95 times 10^(-11)$), 이중 목적 직교 부스팅(추가 파라미터 $+0$개로 유효 랭크 $256 -> 512 -> 896$ 확장)을 #chip[FP64]로 증명했다. 둘째, Zenodo에 박제된 #chip[SHA-256] 잠금 심판관(#chip[L = 836], 중간 힌트 *0 / 1,920*, 5시드)에서 #chip[1,820]개 컨텍스트 게이트 전수를 무스케치(#chip[U = I_16]) #chip[`baddbmm_`] 순방향 RTRL(상대오차 $5.824 times 10^(-16)$)로 추적해 *95.52% ± 1.15%*를 달성, 상태 이월 절단 역전파(#chip[Stateful TBPTT-64], *65.83%*)와 무절단 전체 역전파(#chip[Full BPTT], *82.55%*)를 전 시드에서 제압하며 $L = 64 -> 2,048$ 구간 바이트 단위 상수 메모리(*62.799 MB*)를 실증했다. 셋째, 실제 위키백과 #chip[enwik8] *90,000,000 바이트* 단일 패스 마라톤(#chip[23.42M] 8층)을 *3.78 GB* VRAM·*42.1분* 만에 완주하여 미공개 공식 *5MB* 테스트셋에서 동결 *1.8140 BPB*, 엄밀 인과 온라인 적응(#chip[Prequential Online]) *1.7311 BPB*에 진입함과 동시에, 다층 역전파 대조군과의 잔여 단거리 층간 표현 조각 격차(*0.164–0.388 BPB*)를 정밀 분리했다.
  ]
)

= 1. 수리적 기초: O(1) 무한 문맥 청크 초월 순방향 RTRL 및 이중 직교 부스팅

실제 장문서 학습에서 역전파가 직면하는 근본 딜레마는 전체 활성화 테이프 보존 시의 $O(L)$ 메모리 폭발과, 청크 경계마다 `.detach()`를 호출하는 #chip[Stateful TBPTT]의 장기 인과 단절(근시안화)이다. Round 23은 역전파 테이프 없이 청크 크기 $C$와 전체 길이 $L -> infinity$에 무관한 $O(1)$ 순방향 상태만으로 청크 경계 너머 신용을 전달하는 세 정리를 확립하고 #chip[FP64] 배정밀도로 검증했다.

+ *정리 R23-1 (복소 고속가중치 값 행렬의 엄밀 좌측 인수분해)*: 복소 헤드 고유값 $lambda_h in CC without RR$ ($|lambda_h| < 1$)와 우측 위상 회전 키 $k_t in CC^(d_k)$에 대해 입력 값 투영 $v_t = W_v x_t$를 좌측 비회전 상태로 유지하면, 우측 소거 연산자 $R_t = lambda_h I - beta_t k_t^H k_t$가 좌측 행렬 곱과 가환하므로 모든 시점 $t >= 0$에서 $S_t equiv W_v Z_t$ ($Z_t = Z_(t-1) R_t^T + beta_t x_t k_t^H in CC^(d times d_k)$)가 성립한다. #chip[FP64] 4-청크 검증 결과 인수분해 오차는 *9.44e-16*, 중심 차분 대비 기울기 상대오차는 *3.91e-11*(*코사인 1.00000000*)인 반면, #chip[Stateful TBPTT-16]은 경계 절단으로 상대오차 *96.94%*(*코사인 0.2656*)로 붕괴했다.
+ *정리 R23-2 (WY 블록 삼각 역행렬 재활용 게이트 순방향 RTRL)*: 청크 내 WY 전방 해 $U_("err") = (I_C + L_S)^(-1) "RHS"$에서 이미 계산된 단위 하삼각 역행렬 $T_("inv") = (I_C + L_S)^(-1)$을 재활용하면 추가 삼각 솔버 호출 $0$회로 게이트 민감도 $E_beta = (partial S) slash (partial b_beta) in CC^(d_k times d_k)$를 갱신할 수 있으며, 수치 미분과 *3.95e-11* 일치한다 (#chip[R23-B] 대규모 언어모델에서는 메모리 효율을 위해 $W_v, b_beta$는 엄밀 RTRL을, $W_beta$는 랭크-1 $E_beta times.circle X_beta$ 흔적 근사를 결합).
+ *정리 R23-3 (이중 목적 직교 부분공간 부스팅)*: 바이트 어휘 크기 $V = 256 < d$로 인한 단일 보조 헤드의 영공간($d - 256$ 차원 사각지대)을 해소하기 위해 각 중간층 $ell$이 직접 출력 헤드 $E_("out")$과 랜덤 직교 다중화 헤드 $E_("out") Q_ell$ ($Q_ell in O(d)$)의 볼록 결합 손실을 동시에 최소화하면, 추가 학습 파라미터 *+0개*로 단일 층 활성 랭크가 *256 → 512*로 배가되고 3개 층 누적 시 *896 / 896* 전 차원 풀랭크($sigma_(896) = 0.07424$)를 달성한다.

= 2. 실험 R23-A: 잠금 심판관 L = 836 무힌트 장기 회상 7종 × 5시드 정면 승부

모델 구조 변경 효과를 완전히 배제하기 위해, Zenodo에 공개된 #chip[round9_why_locked.py] (#chip[SHA-256: 31d97e45...]) 및 #chip[solver_round9.py] (#chip[SHA-256: 82440462...])를 단 1바이트도 수정하지 않고 시드 `7..11` 총 *1,920개* 과부하 에피소드(길이 $L = 836$, 중간 힌트 *0 / 1,920*)에서 7종 학습 체제를 비교했다. #chip[SongRyeon R23]는 게이트 가중치 상수 인수($W_eta, W_gamma$)를 선형 우측 소거 점화식 밖으로 묶어내는 무할당 #chip[`cuBLAS baddbmm_`] 커널을 통해 *1,820개* 컨텍스트 게이트 파라미터 전수를 무스케치(#chip[`U = I_16`], #chip[FP64] 상대오차 *5.824e-16*)로 추적했다.

#v(2pt)
#table(
  columns: (2.3fr, 0.75fr, 1.35fr, 1.15fr, 0.9fr, 1.0fr, 1.9fr),
  inset: (x: 4.5pt, y: 3.8pt),
  align: (left, center, center, center, center, center, left),
  stroke: 0.4pt + rgb("#c8c0b0"),
  fill: (_, row) => if row == 0 { rgb("#eae4d7") } else if row == 7 { rgb("#e7f2ea") } else { rgb("#fffdf9") },
  [*학습 체제 (동일 신경망·초기화)*], [*Autograd*], [*시퀀스 메모리 (L=64→2048)*], [*5시드 평균*], [*중앙값*], [*덮어쓰기*], [*시드별 정확도 (7..11, %)*],
  [`Windowed BP (W=64, 무상태)`], [`100%`], [`O(W)`], [`6.82% ± 0.93%`], [`6.51%`], [`9.26%`], [`6.51, 8.33, 7.03, 6.25, 5.99`],
  [`Stateful TBPTT (W=16, 이월)`], [`100%`], [`O(W)`], [`46.56% ± 6.91%`], [`45.05%`], [`61.86%`], [`45.05, 52.60, 37.76, 42.97, 54.43`],
  [`Stateful TBPTT (W=32, 이월)`], [`100%`], [`O(W)`], [`39.01% ± 5.36%`], [`41.15%`], [`51.55%`], [`30.21, 44.27, 38.28, 41.15, 41.15`],
  [`Stateful TBPTT (W=64, 이월)`], [`100%`], [`O(W)`], [`65.83% ± 5.55%`], [`66.41%`], [`86.71%`], [`63.28, 73.70, 66.41, 67.19, 58.59`],
  [`SongRyeon R19A (39K 4행 스케치)`], [*`0%`*], [*`O(1)`*], [`76.04% ± 16.17%`], [`82.03%`], [`85.93%`], [`82.03, 51.82, 86.72, 67.97, 91.67`],
  [`Full BPTT Oracle (836스텝 전체)`], [`100%`], [`3.21 → 99.75 MB`], [`82.55% ± 2.72%`], [`83.33%`], [`94.13%`], [`81.51, 85.42, 84.11, 78.39, 83.33`],
  [*`SongRyeon R23 (Exact O(1))`*], [*`0%`*], [*`62.799 → 62.799 MB`*], [*`95.52% ± 1.15%`*], [*`96.09%`*], [*`99.04%`*], [*`94.27, 96.61, 94.27, 96.35, 96.09`*],
)
#v(2pt)

*핵심 분석*: ① #chip[Stateful TBPTT]는 고속가중치 행렬 $S_t$ 자체를 완벽히 이월하더라도 창 경계에서 미분 사슬을 절단하기 때문에 64스텝 이상 떨어진 쓰기·보존 게이트 학습이 근시안화되어 *65.83%*에 머물렀다. ② #chip[R19A]의 4행 하다마드 확률 스케치가 시드 간 분산(`±16.17%`)을 유발했던 것과 달리, 무스케치 #chip[R23]는 분산을 *14배* 축소(`±1.15%`)하며 *95.52%*로 #chip[Stateful TBPTT-64] 대비 *+29.69%p*, 전역 기울기 노름 클리핑에 제약되는 표준 Adam #chip[Full BPTT] (*82.55%*) 대비 *+12.97%p* 우위를 거두었다(단, $1,950$개 $16 times 16$ 행렬의 무스케치 갱신은 $L <= 836$ 구간에서 시드당 약 `2,074s`의 고정 FLOPs를 투자해 $L -> infinity$ 상수 메모리 *62.799 MB*와 최고 정확도를 맞바꾼 트레이드오프다).

#figure(
  image("../assets/fig6_r23_long_horizon_and_intercept.png", width: 100%),
  caption: [좌: 잠금 `L = 836` 무힌트 장기 회상 5시드 평균·표준편차 비교 (`0%` Autograd R23 `95.52%` 대 `Stateful TBPTT-64` `65.83%`). 우: `R23-B1` `enwik8` 단기(`2.62MB`) 절편 압축 요인 분리 대조 (`6.95M` 및 `23.42M`).]
)

= 3. 실험 R23-B1 & R23-B2: Hutter Prize enwik8 9,000만 바이트 완주 및 공식 5MB 테스트 평가

*단기 절편 요인 분리 (`R23-B1`, `640`스텝 = `2.62MB`)*: `S2_6.9M`(`6L`) 및 `S3_23.4M`(`8L`) 동일 시드 통제 실험 결과, 추가 파라미터가 없는 `r23_noconv`(`2.7148` / `2.6877 BPB`) 단독으로는 정리 R23-1 성립을 위한 $V_("cp")$ 좌측 위상 회전 제거 영향으로 단기 구간에서 `r22`(`2.7046` / `2.6637 BPB`) 대비 BPB가 낮아지지 않았다. 여기에 각 층 정규화 직후 4-tap 인과 단기 합성곱 `conv4`(파라미터 `+0.11%` / `+0.07%`)를 결합한 `r23_full`이 층간 역전파 부재로 약했던 인접 4바이트 서브워드 귀납 경로를 보강하며 *2.6515 BPB*(`6.95M`) 및 *2.6173 BPB*(`23.42M`, #chip[Exact Backprop +conv4] `2.3743 BPB` 대비 VRAM *2.17배* 절감)로 절편을 압축했다.

*`90,000,000` 바이트 단일 패스 완주 마라톤 (`R23-B2`, `S3_23.4M` = `23,423,616` 파라미터 8층)*: 공정한 바이트 단위 일치를 위해 $B = 48$ 병렬 위키백과 스트림을 $"lcm"(256, 96) = 768$ 바이트 배수로 정렬하여 세 방법론 모두 정확히 동일한 *89,985,024 바이트*를 단일 패스로 학습하고, 미공개 공식 테스트셋(`raw[95M:100M]`) 내 동일한 *4,976,640 바이트*(장거리 재등장 바이그램 엔티티 서브셋 `>128..4096B` *2,039,057 바이트*)에서 ① 가중치 동결(#chip[Frozen]) 및 ② Hutter Prize 표준 엄밀 인과 온라인 압축(#chip[Prequential Online]: `advance_state=False`로 예측·채점 선행 후 가중치 갱신, 인과 누수 `< 1e-5` 감사 통과)을 측정했다.

#v(2pt)
#table(
  columns: (2.1fr, 0.7fr, 1.05fr, 0.95fr, 0.85fr, 0.9fr, 0.9fr, 0.95fr, 0.95fr),
  inset: (x: 3.8pt, y: 3.8pt),
  align: (left, center, center, center, center, center, center, center, center),
  stroke: 0.4pt + rgb("#c8c0b0"),
  fill: (_, row) => if row == 0 { rgb("#eae4d7") } else if row == 1 { rgb("#e7f2ea") } else { rgb("#fffdf9") },
  [*방법론 (23.42M 8층 동일)*], [*Autograd*], [*피크 VRAM*], [*90MB 시간*], [*Quick-Val*], [*Test 동결*], [*동결 장거리*], [*Test 온라인*], [*온라인 장거리*],
  [*`SongRyeon R23 (O(1) 스트림)`*], [*`0%`*], [*`3,868.8 MB`*], [*`2,525.9s`*], [`1.8238`], [*`1.8140`*], [`2.0739`], [*`1.7311`*], [`2.0095`],
  [`Iso-VRAM Win-BP (W=96)`], [`100%`], [`4,283.7 MB`], [`3,427.4s`], [`1.6546`], [`1.6501`], [`1.8794`], [`1.5473`], [`1.7900`],
  [`Unconstrained TBPTT (W=256)`], [`100%`], [`11,258.1 MB`], [`1,778.4s`], [`1.4591`], [`1.4265`], [`1.7113`], [`1.3600`], [`1.6409`],
)
#v(2pt)

#figure(
  image("../assets/fig7_r23_enwik8_90mb_marathon.png", width: 100%),
  caption: [좌: `enwik8` `90MB` 단일 패스 학습 궤적 (`221,184 B` Quick-Val 프로브). 우: 미공개 공식 `5MB` 테스트셋(`4,976,640 B`) 동결 및 엄밀 인과 온라인(`Prequential Online`) 최종 `BPB` 비교.]
)

= 4. 공학적 의의, 정직한 한계 진단 및 제3캠프(Round 24) 로드맵

+ *비역전파(`0%` Autograd) 최초의 `1.73 BPB`대 실제 백과사전 압축 및 실시간 가소성 검증*: 기존 비역전파 기법#chip[DFA] 등이 `4.00 BPB` 부근에서 정체되었던 한계를 넘어, #chip[SongRyeon R23]는 백지상태에서 `90MB` 위키백과 원문을 무너지지 않고 소화해 동결 *1.8140 BPB*, 테스트 중 역전파 없이 실시간으로 뇌를 갱신하는 온라인 모드에서 *1.7311 BPB*(`-0.0829 BPB` 순수 온라인 이득)를 달성했다. 또한 동일 메모리 제약의 #chip[Windowed BP (W=96)] (`4.18 GB`, `57.1분`) 대비 메모리는 *10.7%* 적게 쓰면서 학습 속도는 *1.36배*(`42.1분`) 빨랐다.
+ *정직한 한계 진단 — 8층 자연어 층간 표현 조각 격차*: 반면 최종 `5MB` 테스트 압축률 자체에서는 8개 층을 동시에 역전파로 조각하는 #chip[Windowed BP (W=96)] (`1.6501 / 1.5473 BPB`) 및 `2.91배` VRAM을 사용하는 #chip[Unconstrained TBPTT-256] (`1.4265 / 1.3600 BPB`)이 여전히 *0.164–0.388 BPB* 앞섰다. 기동 자가 감사에서 청크 내부 복소 WY 닫힌 역연산이 #chip[Autograd]와 `< 1e-4`로 완벽히 일치함이 확인되었으므로, 이 잔여 격차는 블록 내부 수치 오차가 아니라 *활성화 테이프 없이 상위 층의 의미론적 오차로 하위 층의 서브워드 특징을 조각하는 층간 신용 전달(`Inter-Layer Credit Sculpting`)* 부재에서 기인한다.
+ *제3캠프(`Round 24`) 직결 방향*: ① 수리 엔진 측면에서는 $O(1)$ 시간·메모리를 유지한 채 인접 층 간 저차원 예측 부호화/평형 피드백을 연결해 `0.16–0.37 BPB` 층간 표현 격차를 정면 압축하고, ② 에이전트 오케스트라 측면에서는 후속 반응 모방 점수(`Imitation`)와 객관적 과업 지휘 성과(`Task Outcome`)를 분리한 실시간 Prequential 기능적 의지 계층으로 확장한다.
