#set page(
  paper: "a4",
  margin: (top: 15mm, bottom: 16mm, left: 15mm, right: 15mm),
  footer: context [
    #set text(font: "Malgun Gothic", size: 7.8pt, fill: rgb("#5c635d"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cfc8b8"))
    #v(2pt)
    #grid(
      columns: (1fr, auto),
      [송련(松鍊) Round 21–22 기술 백서: 복소 단방향 다이오드 및 1.07억 파라미터 무역전파 스케일링 법칙 · 허정후 (2026-12-27)],
      [#counter(page).display("1 / 1", both: true)]
    )
  ]
)

#set text(
  font: ("Malgun Gothic", "Segoe UI"),
  size: 9.1pt,
  fill: rgb("#1a211b"),
  lang: "ko"
)

#set par(
  leading: 0.60em,
  justify: true
)

#show heading.where(level: 1): it => block(
  above: 11pt,
  below: 6pt,
  breakable: false,
  grid(
    columns: (3.5pt, 1fr),
    column-gutter: 7pt,
    rect(width: 3.5pt, height: 13pt, fill: rgb("#1e5631"), radius: 1pt),
    align(horizon, text(size: 11.2pt, weight: "bold", fill: rgb("#16281b"), it.body))
  )
)

#show heading.where(level: 2): it => block(
  above: 8pt,
  below: 4pt,
  breakable: false,
  text(size: 9.7pt, weight: "bold", fill: rgb("#23482e"), it.body)
)

#let chip(body) = box(
  fill: rgb("#f3efe6"),
  stroke: 0.4pt + rgb("#d8d0c0"),
  inset: (x: 3.5pt, y: 1pt),
  outset: (y: 1.3pt),
  radius: 2pt,
  text(font: ("Consolas", "Malgun Gothic"), size: 8.2pt, fill: rgb("#1e5631"), body)
)

// Title Banner
#block(
  width: 100%,
  fill: rgb("#faf7f0"),
  stroke: 0.8pt + rgb("#1e5631"),
  radius: 4pt,
  inset: (x: 12pt, y: 10pt),
  [
    #text(size: 8.2pt, weight: "bold", fill: rgb("#c85a32"))[SONGRYEON RESEARCH MONOGRAPH · ROUND 21 & ROUND 22 FINAL ARCHIVE]
    #v(3pt)
    #text(size: 14.0pt, weight: "bold", fill: rgb("#142418"))[단방향 복소 다이오드($CC without RR -> RR$)와 1.07억 파라미터 무역전파(#chip[0% Autograd]) 스케일링 법칙]
    #v(3pt)
    #text(size: 8.6pt, fill: rgb("#3c463e"))[
      저자: 허정후 (송련 연구소) · 하드웨어: Atlas (Dual GPU / CPU Ledger) & NVIDIA GeForce RTX 5080 (16GB GDDR7) · 일자: 2026-12-27
    ]
  ]
)

#v(5pt)

// Executive Summary Box
#block(
  width: 100%,
  fill: rgb("#f2f7f3"),
  stroke: (left: 3pt + rgb("#1e5631"), rest: 0.4pt + rgb("#bdd0c2")),
  inset: 8pt,
  radius: 2pt,
  [
    *핵심 실증 요약 (독립 적대적 감사 Round 21 `6/6 PASS` · Round 22 `6/6 PASS` 완료)* \
    1. *복소 단방향 다이오드 및 오케스트라 (Round 21)*: 실수가 아닌 복소수($z in CC without RR$)를 절대 정보 층에 배정하고 단일 실수 사영 $Pi_phi (z) = "Re"(e^(-i phi) dot.c z)$만 상대 정보 층으로 내보내어($dim ker Pi_phi = d_k > 0$), 하위 상대 층의 역방향 오염을 대수적으로 차단했다. 에이전트 오케스트라 연속성 아레나(14케이스)에서 기존 실수 코사인 RAG 가드가 `35.71%`로 붕괴하는 의미 반전 공격을 *`100.0%` (`14/14`)* 방어했으며, `L = 2,048` 5-시드 장문맥 순서 추론 정확도를 실수 모델 대비 *`+19.2 ~ +23.1%p`*(`35.06% → 58.16%`) 끌어올렸다. \
    2. *1.07억 파라미터 무역전파 스케일링 법칙 (Round 22)*: #chip[loss.backward()]와 층간 역방향 오차 전파를 *`0%`* 쓰는 *송련 R22 (`WY-ℂS-FWeProp`)*가 표준 Hutter Prize #chip[enwik8] 코퍼스에서 `1.73M`(4층) → `6.95M`(6층) → `23.41M`(8층) → *`106.76M`(12층)* 전 구간 단조 멱법칙 하강(*$alpha = 0.02071$, $R^2 = 0.9930$*; 무가정 순수 회귀 *$R^2 = 0.9937$*)을 달성했다. 고전 무역전파 기준선 DFA($R^2 = 0.2357$)가 정체·붕괴한 구간에서 전역 역전파 총 하락폭의 *`70.9%`*를 보존했다. \
    3. *`106.76M` 장문맥 `O(1)` 학습 메모리 및 속도 역전*: 문맥 길이를 `L = 256 → 16,384`로 `64배` 늘리는 동안 전역 역전파는 `2.08 GB → 34.39 GB`(WDDM 스필)로 폭증하다 `16,384`에서 *CUDA OOM 붕괴*한 반면, 송련 R22는 전 구간 *`1.80 GB` (`1,841.71 MB`) 고정 `O(1)` VRAM*을 유지하며 `8K`에서 *`3.65배` 빠른 학습 속도*를 기록했다.
  ]
)

= 1. Round 21 — 절대/상대 정보 복소 다이오드 이론 및 에이전트 오케스트라

송련 코어 철학인 *"절대 정보에서 상대 정보로의 흐름은 가능하나 그 역은 성립하지 않는다"*를 신경망과 다중 에이전트 거버넌스에 직접 이식하기 위해 4개의 배정밀도(`FP64`, `0%` Autograd) 정리를 수립하고 수치 검증했다.

#table(
  columns: (auto, 1.3fr, 2.2fr),
  inset: 5.5pt,
  stroke: 0.4pt + rgb("#cfc8b8"),
  fill: (x, y) => if y == 0 { rgb("#eae4d7") } else if calc.odd(y) { rgb("#fcfaf5") } else { white },
  [*정리*], [*수리적 구조*], [*FP64 기계 정밀도 검증 결과 (`verify_complex_theorems_fp64.json`)*],
  [*정리 C1* \ 복소 다이오드],
  [$Pi_phi (z) = "Re"(e^(-i phi) dot.circle z) : CC^d -> RR^d$ \ 단일 위상 렌즈 사영],
  [동일 복소 절대 원천에서 다중 실수 관점 복원 오차 `4.44e-16`; 영공간 교란(`L2 = 10.0`) 비가시성 `4.44e-16`; 역방향 야코비안 영 특이값 정확히 `0.0`.],
  [*정리 C2* \ 에르미트 백색화],
  [$M_(t+1) = P_t tilde(M)_t P_t^H succ 0$ \ 복소 실베스터 합동 갱신],
  [복소 조르당 갱신이 양정치성을 상실(`min_eig = -0.0455`)하는 조건에서 에르미트 양정치성 보존(`min_eig = +0.0214`, 왜곡 노름 `0.0`).],
  [*정리 C3* \ 복소 순방향 RTRL],
  [유니터리 DFT-16 좌측 스케치 \ Wirtinger 순방향 감도 전파],
  [복소 위상 시계 $omega_j$를 포함한 44개 파라미터 전수 중앙 유한차분 대조 최대 오차 `2.24e-10`, 교환자 오차 `5.02e-15`.],
  [*정리 C4* \ 위상 토크 불변량],
  [열린 반평면 위상 부호화 \ $theta in (-4 pi / 9, +4 pi / 9)$],
  [12,000회 시행 중 위양성 `0`, 위음성 `0`, 쌍극자 상쇄 위조 `2,000 / 2,000` 전량 검출. 14케이스 오케스트라 아레나 `100.0%`(`14/14`) 통과.]
)

= 2. Round 22 — Hutter Prize `enwik8` 1.07억 파라미터 무역전파 스케일링 법칙

무역전파 학습법이 장난감 규모를 넘어 `100M+` 깊은 계층 구조에서도 멱법칙 기울기($alpha > 0$)를 유지하는지 검증하기 위해, 다음 세 가지 수리적 장치를 결합한 *송련 R22 (`Hybrid Multi-Scale WY-ℂS-FWeProp`)* 아키텍처를 설계했다.
- *50/50 실수·복소 다중 스케일 주파수 분할*: 각 층 헤드의 절반은 무위상 실수 내용 기억($omega = 0$), 절반은 고유 각속도 $lambda_(l,h) = gamma_(l,h) e^(i omega_(l,h))$를 지닌 복소 위상 기억으로 작동하며 단일 실수 다이오드 `O_cp = Re(e^{-i phi} Zeta_cp)`로만 판독된다.
- *닫힌 형식 청크 WY 삼각 수반 해법 (`0%` Autograd)*: `C = 64` 인과 청크 빠른 가중치 갱신에 대해 상삼각 선형계 $(I + L_S^H) g_("rhs") = M_("causal")^H g_R$를 닫힌 형식으로 풀어 `FP32` 정답 미분과 상대오차 `< 1e-4`로 일치시켰다(미래 토큰 누수 `< 1e-5`).
- *등거리 직교 부분공간 다중화 (`+0` 파라미터)*: 바이트 어휘($V = 256$)에서 공유 출력 사전 $E_("out") in RR^(256 times d)$의 계수가 최대 `256`으로 제한되어 $d > 256$(최대 `896`) 확장 시 $d - 256$차원이 영공간에 빠지는 현상을 막기 위해, 중간 층 $l < D-1$에 고정 직교행렬 $Q_l in O(d)$를 곱한 $E_l = E_("out") Q_l$을 적용했다. $E_l E_l^T = E_("out") E_("out")^T$로 바이트 간 의미 기하를 완벽히 보존하면서 `896`차원 전 채널을 활용한다.

#figure(
  image("../assets/fig4_r22_scaling_law_enwik8.png", width: 100%),
  caption: [표준 Hutter Prize `enwik8`(모델당 `2,621,440` 고유 바이트 단일 패스, 16병렬 연속 스트림)에서 측정한 `1.73M → 106.76M` 검증 BPB 스케일링 곡선(좌) 및 피크 학습 메모리(우).]
)

#table(
  columns: (1.25fr, auto, auto, auto, auto, 1.45fr),
  inset: 5pt,
  align: (left, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cfc8b8"),
  fill: (x, y) => if y == 0 { rgb("#eae4d7") } else if y == 5 { rgb("#eef5f0") } else { white },
  [*스케일 (`층, 폭, 헤드`)*], [*파라미터 수*], [*DFA (`0%`)*], [*송련 R22 (`0%`)*], [*역전파 (`100%`)*], [*R22 vs 역전파 VRAM (시간)*],
  [`S1_1.7M` (`4L, d=192, H=6`)], [`1,727,064`], [`4.0662`], [*`2.7422`*], [`2.5430`], [*`0.40 GB`* (`77.8s`) vs `0.72 GB` (`91.6s`)],
  [`S2_6.9M` (`6L, d=320, H=10`)], [`6,946,620`], [`4.2264`], [*`2.6945`*], [`2.4471`], [*`0.71 GB`* (`113.5s`) vs `1.68 GB` (`135.1s`)],
  [`S3_23.4M` (`8L, d=512, H=16`)], [`23,407,232`], [`4.0321`], [*`2.6621`*], [`2.3766`], [*`1.30 GB`* (`151.0s`) vs `3.53 GB` (`180.6s`)],
  [`S4_101.5M` (`12L, d=896, H=28`)], [*`106,759,632`*], [`4.0049`], [*`2.6014`*], [`2.3444`], [*`3.33 GB`* (`230.6s`) vs `9.76 GB` (`277.4s`)],
  [*멱법칙 지수 $alpha$ ($R^2$)*], [*`61.8×` 확장*], [`0.00893` (`0.24`)], [*`0.02071` (`0.9930`)*], [`0.03509` (`0.9517`)], [*`106.8M` VRAM `2.93×` 절감 · `17%` 가속*]
)

= 3. `106.76M`(12층) 장문맥 `O(1)` 학습 메모리 및 지연시간 교차 (`L = 256 → 16,384`)

#figure(
  image("../assets/fig5_r22_vram_crossover_101m.png", width: 100%),
  caption: [`106.76M`(12층, `B = 2`) 모델에서 문맥 길이 `L = 256 → 16,384` 확장에 따른 피크 할당 학습 메모리(좌) 및 스텝당 학습 시간(우) 교차 실측.]
)

#table(
  columns: (auto, 1.1fr, 1.35fr, 0.95fr, 1.35fr),
  inset: 5pt,
  align: (right, right, right, right, right),
  stroke: 0.4pt + rgb("#cfc8b8"),
  fill: (x, y) => if y == 0 { rgb("#eae4d7") } else if y >= 4 { rgb("#f4f8f5") } else { white },
  [*문맥 길이 `L`*], [*송련 R22 (`0%` Autograd)*], [*전역 역전파 (`Full BPTT`)*], [*송련 R22 시간*], [*전역 역전파 시간 (상태)*],
  [`256`], [*`1.80 GB` (`1,841.71 MB`)*], [`2.08 GB` (`2,128.66 MB`)], [`0.49 s`], [`0.40 s` (단문맥 정상)],
  [`1,024`], [*`1.80 GB` (`1,841.71 MB`)*], [`4.71 GB` (`4,827.99 MB`)], [`1.94 s`], [`1.40 s` (메모리 `2.62×`)],
  [`2,048`], [*`1.80 GB` (`1,841.71 MB`)*], [`8.94 GB` (`9,150.90 MB`)], [`3.83 s`], [`2.69 s` (메모리 `4.97×`)],
  [*`4,096` (교차)*], [*`1.80 GB` (`1,841.71 MB`)*], [`17.42 GB` (16GB 초과 WDDM 스필)], [*`7.65 s` (`1.50×` 빠름)*], [`11.46 s` (PCIe 스래싱 시작)],
  [*`8,192`*], [*`1.80 GB` (`1,841.71 MB`)*], [`34.39 GB` (`19.1×` 메모리 폭증)], [*`15.22 s` (`3.65×` 빠름)*], [`55.59 s` (심각한 PCIe 병목)],
  [*`16,384`*], [*`1.80 GB` (`1,841.71 MB`)*], [*`CUDA OOM CRASH` (~68 GB 요구)*], [*`30.61 s` (선형 `O(L)`)*], [*`실패 (학습 불가)`*]
)

= 4. 독립 적대적 감사 (`6 / 6 PASS`) 경계 조건 및 정직한 한계 명시

1. *무가정 회귀 강건성*: 바닥 상수(`bpb_floor = 1.05`) 가정을 완전히 제거한 순수 $log("BPB")$ 대 $log(N)$ 회귀(`floor = 0.0`)에서도 송련 R22는 *$alpha = +0.01257 > 0$, $R^2 = 0.9937$*로 선형성이 오히려 더 높아져 통계적 바닥값 조정이 전혀 없음을 확인했다.
2. *공유 판독 나침반 및 DFA 범위*: 동일 스텝 내 상위 층 → 하위 층/입력 임베딩 오차 역전파는 `0%`이나, 중간 층의 $E_l = E_("out") Q_l$은 직전 스텝에 최상위 층이 갱신한 공유 출력 사전 $E_("out")$을 읽기 전용으로 참조한다(가중치 공유 타깃 정렬). `DFA` 비교군은 출력·FFN·투영층 중심의 고전 무작위 피드백 기준선이다.
3. *상수항 격차 및 청크 경계*: 단문맥(`L = 256`) 동일 파라미터 절대 손실에서는 전역 역전파가 약 `0.20 ~ 0.26 BPB` 앞선다(`106.76M` 기준 `2.3444` vs `2.6014`). R22는 순방향 빠른 가중치 상태를 `L = 16,384` 전 구간에 연속 이월하되 수반 미분은 `C = 64` 청크 내부와 현재 층에서 즉시 완결·해제하여 *시간 `O(1)` + 깊이 `O(1)` 학습 메모리*를 동시에 달성한다. Windows 환경에서 역전파가 `4K/8K`에서 즉시 종료되지 않고 급감속한 것은 WDDM 드라이버의 호스트 RAM PCIe 페이징 때문이며, 순수 물리 VRAM 기준으로는 `L = 4,096`에서 이미 `16 GB` 한계를 초과했다.
