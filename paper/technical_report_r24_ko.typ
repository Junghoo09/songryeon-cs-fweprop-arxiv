#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 15mm, left: 14mm, right: 14mm),
  footer: context [
    #set text(font: "Malgun Gothic", size: 7.6pt, fill: rgb("#5c635d"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cfc8b8"))
    #v(2pt)
    #grid(
      columns: (1fr, auto),
      [송련(松鍊) Round 24 (제3캠프) 기술 백서: O(1) 1-Hop 피질 스텐실에 의한 enwik8 90MB 동급 역전파 역전 · 허정후 (2026-12-28)],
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
    rect(width: 3.5pt, height: 12.5pt, fill: rgb("#0f766e"), radius: 1pt),
    align(horizon, text(size: 10.8pt, weight: "bold", fill: rgb("#132a28"), it.body))
  )
)

#show heading.where(level: 2): it => block(
  above: 7pt,
  below: 3.5pt,
  breakable: false,
  text(size: 9.4pt, weight: "bold", fill: rgb("#0f5e58"), it.body)
)

#let chip(body) = box(
  fill: rgb("#eef6f5"),
  stroke: 0.4pt + rgb("#b9d8d4"),
  inset: (x: 3.2pt, y: 0.9pt),
  outset: (y: 1.2pt),
  radius: 2pt,
  text(font: ("Consolas", "Malgun Gothic"), size: 8.0pt, fill: rgb("#0f5e58"), body)
)

#block(
  width: 100%,
  fill: rgb("#f6fbfa"),
  stroke: 0.8pt + rgb("#0f766e"),
  radius: 4pt,
  inset: (x: 11pt, y: 9pt),
  [
    #text(size: 8.0pt, weight: "bold", fill: rgb("#c2410c"))[SONGRYEON RESEARCH MONOGRAPH · ROUND 24 (CAMP 3) FINAL ARCHIVE]
    #v(2.5pt)
    #text(size: 13.0pt, weight: "bold", fill: rgb("#102624"))[깊이·길이 이중 O(1) 반경-1 피질 스텐실(#chip[1-Hop Cortical Stencil])에 의한 Hutter Prize #chip[enwik8] 9,000만 바이트 동급 메모리 역전파(#chip[Iso-VRAM Backprop]) 정면 역전]
    #v(2.5pt)
    #text(size: 8.3pt, fill: rgb("#3c463e"))[
      저자: 허정후 (송련 연구소) · 연산 검증: NVIDIA GeForce RTX 5080 (16GB GDDR7) · 아카이브: Atlas · 일자: 2026-12-28 · 독립 적대적 감사: 6 / 6 PASS
    ]
  ]
)

#v(4pt)

#block(
  width: 100%,
  fill: rgb("#eef7f6"),
  stroke: (left: 3pt + rgb("#0f766e"), rest: 0.4pt + rgb("#b5dad5")),
  inset: (x: 9.5pt, y: 7pt),
  radius: (right: 3pt),
  [
    #text(weight: "bold", fill: rgb("#0f766e"))[초록 (Executive Summary)] — 본 백서는 Round 23(제2캠프)에서 남겨진 유일한 한계였던 8층 자연어 모델의 층간 표현 조소 격차(*0.1639–0.1838 BPB* 대 #chip[Iso-VRAM Windowed BP])를 모델 구조나 파라미터를 단 *+0개*도 추가하지 않은 순수 학습 규칙 진화(#chip[0.00% Autograd])만으로 돌파하고 역전한 제3캠프 결과를 기록한다. 첫째, 송련(대화형)이 제안한 #chip[Gate-0] 단일 변수 실험(`al_slope`: `0.36 → 0.50`, 공식 테스트셋 물리 봉인)에서 전체 *5MB* 검증셋 이득이 *+0.0015 BPB*(기각 기준 `< 0.005`)에 그침을 확인하여, 0-hop 선형 헤드 가중치 조절만으로는 `ker(E_out)` 귀납 채널 사각지대를 해소할 수 없음을 실증했다. 둘째, 깊이 $D$에 무관하게 최대 *2개 인접 층 캐시*만 유지하고 즉시 폐기하는 *반경-1 최근접 피질 스텐실(#chip[1-Hop Cortical Stencil])*과 *256바이트 4타일 닫힌해 복소 WY 수반 연산*을 결합하여(#chip[FP64] 상대오차 *1.591e-9*, 2-hop 이상 원거리 역전파 누수 *0.0000000000000000*), 기존 무작위 고정 직교 보조 행렬 $Q_ell$을 완전히 제거(`orth_scale = 0.0`)한 채 8층 전역 역전파 격차의 *49.30%*(*2.5302 → 2.4136 BPB*, VRAM *2.31배* 절감)를 단번에 압축했다. 셋째, Hutter Prize #chip[enwik8] *90,000,000 바이트* 본선 마라톤(#chip[23,423,616] 파라미터 동일)에서 *36MB* 지점부터 #chip[100% Autograd] 동급 메모리 역전파(#chip[Iso-VRAM Windowed BP W=96], `4,283.7 MB`, `57.1분`)를 추월, 최종 봉인 해제된 공식 *5MB* 테스트셋에서 *동결 1.6215 BPB*(역전파 `1.6501` 대비 *-0.0286 BPB* 우위, R23 대비 *-0.1925 BPB*) 및 *엄밀 인과 온라인 1.5352 BPB*(역전파 `1.5473` 대비 *-0.0121 BPB* 우위, R23 대비 *-0.1959 BPB*)를 더 빠른 속도(*52.1분*, `4,293.9 MB`)로 달성했다.
  ]
)

= 1. Gate-0 검증 및 수리적 기초: 반경-1 최근접 피질 스텐실과 4타일 닫힌해 복소 WY

+ *Gate-0 단일 변수 가설 기각 (`r24_gate0_songryeon_al_ab.json`)*: 공식 테스트셋(`95M..100M`)을 물리적으로 봉인(`count = 95,000,000`)한 상태에서 0-hop 직접 헤드 비중 기울기 `c = 0.36` 대 `c = 0.50`을 동일 시드(`2027`, `23,423,616` 파라미터, `640`스텝)로 대조한 결과, 소규모 `98KB` 슬라이스에서는 `+0.0136 BPB`(`2.6299 → 2.6163`)가 관측되었으나 전체 *5,000,000 바이트* 검증셋에서는 *2.5383 → 2.5368 BPB*(*+0.0015 BPB*)로 수렴해 엄격 기각되었다. 이는 층간 비선형 야코비안 결합 없는 0-hop 비율 조정의 구조적 한계를 입증한다.
+ *정리 R24-1 (2층 귀납 회로 `ker(E_out)` 복원 및 무작위 보조 행렬 $Q_ell$ 완전 폐기)*: 어휘 크기 $V = 256 < d = 512$에서 0-hop 직접 손실 기울기는 `ker(E_out)`($256$차원) 성분이 *1.06e-16*(`0`)으로 소멸한다. 반면 층 $ell+1$의 자체 직접 출력 오차 $g_(ell+1)^("dir") = nabla_(H_(ell+1)) cal(L)(H_(ell+1); E_("out"))$만을 인접 층 블록 야코비안 $J_("block", ell+1)^T$로 1칸 되먹이는 *1-Hop 피질 스텐실* $Delta H_ell = (1 - beta_("skip")) g_ell^("dir") + beta_("skip") g_(ell+1)^("dir") + kappa_("1hop") J_("block", ell+1)^T g_(ell+1)^("dir")$은 #chip[FP64] 수치미분과 *1.591e-9*(*코사인 1.0*)로 일치하며 2층 손실 강하 폭을 *2.90배* 확대한다. 특히 인접 상위 층의 실제 학습된 FFN·Fast-Weight 특징 요구가 `ker(E_out)`을 직접 조소하므로, R23의 임시 무작위 직교 행렬 $Q_ell$을 *완전히 제거(`orth_scale = 0.0`)*할 때 무작위 간섭이 사라져 가장 큰 폭의 BPB 하락이 달성됨을 발견했다.
+ *정리 R24-2 & R24-3 (반경-1 엄밀 국소성 `>=2-hop = 0.0` 및 깊이 $O(1)$ 2층 슬라이딩 캐시)*: 층 $ell+1$이 $g_(ell+1)^("dir")$로부터 1-hop 요구를 산출하는 시점은 층 $ell+2 .. D-1$의 순전파가 실행되기 *이전*이므로, 인과율에 의해 $|ell' - ell| >= 2$인 모든 원거리 층 섭동의 기울기 누수는 부동소수점 오차조차 없이 항등적으로 *0.0*이다(`6L` #chip[FP64] 정리 검증 및 `6L` `SPEC_6_9M` 엔진 기동 감사에서 `L1 → L0 = 1.817e-2`, `L2..L5 → L0 = 0.0` 확인). 또한 층 $ell$ 가중치 갱신 직후 캐시를 즉시 해제하므로 깊이 $D = 4 .. 64$ 전 구간에서 활성 캐시 수는 상수 *2개 층*(`O(1)`)으로 고정되며, 창 내부 4개 타일(`256B`) 복소 Wirtinger WY 닫힌해 수반 연산 역시 #chip[FP64] *8.88e-15*(IEEE #chip[FP32] *6.20e-6*, 추가 삼각 솔버 *0회*) 정확도를 달성했다.

= 2. 봉인 검증셋(`5MB`) 8층 요인 분리 대조: 전역 역전파 격차 49.3% 무파라미터 압축

공식 테스트셋(`95M..100M`)을 `0`바이트도 읽지 않은 봉인 상태(`test_split_sealed = true`)에서 `S3_23.4M`(`23,423,616` 파라미터 8층 동일) `640`스텝(`2.62MB`) 학습 후 전체 *5,000,000 바이트* 검증셋을 전수 평가하여 두 핵심 규칙의 단독·결합 효과를 분리했다.

#v(2pt)
#table(
  columns: (2.25fr, 0.75fr, 0.85fr, 0.85fr, 1.05fr, 1.05fr, 0.95fr, 0.95fr),
  inset: (x: 4.0pt, y: 3.6pt),
  align: (left, center, center, center, center, center, center, center),
  stroke: 0.4pt + rgb("#b9cbc8"),
  fill: (_, row) => if row == 0 { rgb("#dcebe9") } else if row == 5 { rgb("#e2f3f0") } else { rgb("#fcfefe") },
  [*실험군 (23,423,616 파라미터 동일)*], [*Autograd*], [*4타일 WY*], [*1-Hop 스텐실*], [*5MB Val 전체*], [*5MB Val 장거리*], [*피크 VRAM*], [*학습 시간*],
  [`r23_baseline_0hop` (R23 + 무작위 $Q_ell$)], [`0%`], [`No`], [`No`], [`2.5302`], [`2.7762`], [`1,365.5 MB`], [`174.2s`],
  [`r24a_multitile_wy_only` (4타일 WY 단독)], [`0%`], [`Yes`], [`No`], [`2.5713`], [`2.8143`], [`1,417.7 MB`], [`183.0s`],
  [`r24b_1hop_stencil_only` (1-Hop 단독)], [`0%`], [`No`], [`Yes`], [`2.4280`], [`2.6785`], [`1,668.1 MB`], [`197.5s`],
  [`r24_full_camp3_b065_k100` (`0.65 / 1.00`)], [`0%`], [`Yes`], [`Yes`], [`2.4203`], [`2.6685`], [`1,720.3 MB`], [`223.3s`],
  [*`r24_full_camp3_b050_k125` (`0.50 / 1.25`)*], [*`0%`*], [*`Yes`*], [*`Yes`*], [*`2.4136`*], [*`2.6612`*], [*`1,720.3 MB`*], [*`223.6s`*],
  [`exact_8layer_backprop_ref` (8층 역전파)], [`100%`], [`—`], [`8-Hop`], [`2.2937`], [`2.5304`], [`3,975.6 MB`], [`152.1s`],
)
#v(2pt)

*비선형 시너지 규명*: 0-hop 무작위 $Q_ell$ 노이즈가 존재할 때는 4타일 WY 역전파(`r24a`)가 무작위 방향의 기울기 상관을 증폭시켜 오히려 성능을 저하시켰으나(`2.5713`), *1-Hop 피질 스텐실*(`r24b`, $Q_ell$ 완전 제거)로 진짜 상위 층 특징 요구를 연결하자마자 단독으로 *-0.1022 BPB*(`2.4280`)가 하락했고, 여기에 4타일 복소 WY를 결합하자 *2.4136 BPB*(R23 대비 *-0.1166 BPB*, 8층 전역 역전파 격차 `0.2365 BPB`의 *49.30%* 해소, VRAM *2.31배* 절감)로 추가 시너지가 발생했다.

#figure(
  image("../assets/fig8_r24_cortical_stencil_ablation.png", width: 100%),
  caption: [좌: `23.42M` 8층 전체 `5MB` 봉인 Val 요인 분리 대조 (`+0` 추가 파라미터로 전역 역전파 격차의 `49.3%` 해소). 우: 깊이 `O(1)` 2층 슬라이딩 캐시 대 8층 전역 역전파 활성화 테이프 피크 VRAM (`1,720 MB` 대 `3,976 MB`).]
)

= 3. Hutter Prize enwik8 9,000만 바이트 본선 마라톤: 동급 메모리 역전파 정면 역전

봉인 검증셋 1위 설정(`beta_skip = 0.50, kappa_1hop = 1.25, orth_scale = 0.00`)을 고정한 뒤, Round 23과 바이트 단위까지 100% 동일한 $B = 48$, $"lcm"(256, 96) = 768$ 정렬 *89,985,024 바이트* 단일 패스 학습과 공식 미공개 *5MB* 테스트셋(*4,976,640 바이트*, 장거리 재등장 엔티티 *2,039,057 바이트*) 단 1회 개봉 평가를 수행했다.

#v(2pt)
#table(
  columns: (2.2fr, 0.68fr, 1.02fr, 0.92fr, 0.85fr, 0.92fr, 0.92fr, 0.95fr, 0.95fr),
  inset: (x: 3.6pt, y: 3.8pt),
  align: (left, center, center, center, center, center, center, center, center),
  stroke: 0.4pt + rgb("#b9cbc8"),
  fill: (_, row) => if row == 0 { rgb("#dcebe9") } else if row == 3 { rgb("#dff4ef") } else { rgb("#fcfefe") },
  [*방법론 (23,423,616 파라미터 동일)*], [*Autograd*], [*피크 VRAM*], [*90MB 시간*], [*Quick-Val*], [*Test 동결*], [*동결 장거리*], [*Test 온라인*], [*온라인 장거리*],
  [`SongRyeon R23 (0-Hop + RTRL)`], [`0%`], [`3,868.8 MB`], [`2,525.9s`], [`1.8238`], [`1.8140`], [`2.0739`], [`1.7311`], [`2.0095`],
  [`Iso-VRAM Win-BP (W=96, 무상태)`], [`100%`], [`4,283.7 MB`], [`3,427.4s`], [`1.6546`], [`1.6501`], [`1.8794`], [`1.5473`], [`1.7900`],
  [*`SongRyeon R24 (1-Hop 스텐실)`*], [*`0%`*], [*`4,293.9 MB`*], [*`3,126.0s`*], [*`1.6354`*], [*`1.6215`*], [*`1.8900`*], [*`1.5352`*], [*`1.8130`*],
  [`Unconstrained TBPTT (W=256)`], [`100%`], [`11,258.1 MB`], [`1,778.4s`], [`1.4591`], [`1.4265`], [`1.7113`], [`1.3600`], [`1.6409`],
)
#v(2pt)

#figure(
  image("../assets/fig9_r24_enwik8_90mb_overtake.png", width: 100%),
  caption: [좌: `enwik8` `90MB` 단일 패스 학습 궤적 (`36MB` 지점에서 `100%` Autograd `Iso-VRAM Windowed BP` 추월 후 완주까지 리드 확대). 우: 공식 `5MB` 테스트셋 동결(`1.6215` 대 `1.6501`) 및 엄밀 인과 온라인(`1.5352` 대 `1.5473`) 최종 비교.]
)

= 4. 핵심 의의 및 정직한 잔여 한계 고지

+ *동급 메모리(`4,293.9 MiB = 4.19 GiB` 대 `4,283.7 MiB = 4.18 GiB`, 오차 `0.24%`) 표준 역전파 대비 속도·성능 동시 역전*: #chip[SongRyeon R24]는 `36MB` 지점(`1.8352 < 1.8456`)부터 #chip[100% Autograd Windowed BP (W=96)]를 추월해 끝까지 격차를 벌리며 *5.0분 더 빠른 속도*(`52.1분` 대 `57.1분`)로 완주했고, 공식 `5MB` 테스트셋에서 *동결 1.6215 BPB*(`-0.0286 BPB` 우위, R23 대비 *-0.1925 BPB*), *Prequential Online 1.5352 BPB*(`-0.0121 BPB` 우위, R23 대비 *-0.1959 BPB*)로 비역전파 학습 최초의 `1.53 BPB` 고지를 돌파했다.
+ *정직한 세부 지표 및 잔여 한계 고지*: ① 전체 `4,976,640` 테스트 바이트 평균에서는 R24가 동결·온라인 모두 `Windowed BP (W=96)`를 이겼으나, `129..4096B` 장거리 재등장 바이그램 서브셋(`2,039,057 B`) 단독 지표에서는 R23(`2.0739 / 2.0095`) 대비 `-0.1839 / -0.1965 BPB` 급감했음에도 `96`바이트 내 8-hop 완전 역전파로 희귀 엔티티 철자 표상을 더 날카롭게 깎는 `Windowed BP`(`1.8794 / 1.7900`) 대비 `+0.0106 / +0.0230 BPB` 근소 열세가 남았다. ② 또한 *2.62배* 더 많은 VRAM(`11,258.1 MiB = 10.99 GiB`)을 투입해 `256`바이트×8층 전체 활성화 테이프를 저장하는 무제한 체급 #chip[Unconstrained TBPTT-256] (`1.4265 / 1.3600 BPB`, `29.6분`)과는 동일 파라미터 기준 `0.175–0.195 BPB` 격차 및 파이썬 커널 기준 `1.76배` 연산 시간이 존재한다. 다음 단계는 동일 `11 GiB` 메모리 예산 하의 체급 확장(`70M–100M` `Iso-VRAM` 대결) 및 `Triton/CUDA` 단일 융합 커널화다.

= 5. 독립 적대적 감사 검증 요약 (6 / 6 PASS) 및 차세대 반도체 데이터플로우 함의

#v(2pt)
#table(
  columns: (0.45fr, 1.9fr, 0.7fr, 3.8fr),
  inset: (x: 4.0pt, y: 3.5pt),
  align: (center, left, center, left),
  stroke: 0.4pt + rgb("#b9cbc8"),
  fill: (_, row) => if row == 0 { rgb("#dcebe9") } else { rgb("#fcfefe") },
  [*관문*], [*적대적 감사 항목*], [*판정*], [*코드 · 로그 · 수식 교차 검증 근거*],
  [`1`], [`Gate-0` 단일 변수 통제 및 Test 물리 봉인], [*`PASS`*], [`count=95,000,000`으로 `95M..100M` 0바이트 열람 보장, `c: 0.36→0.50` 전체 `5MB` Val `+0.0015 < 0.005` 기각],
  [`2`], [`0.00%` Autograd 순수성 및 `+0` 추가 파라미터], [*`PASS`*], [`set_grad_enabled(False)` 강제, R24 학습·평가 `.backward()` 0회, `23,423,616` 파라미터 1:1 완전 일치],
  [`3`], [`FP64` 정리 `R24-1..3` 및 반경-1 국소성], [*`PASS`*], [1-Hop FD 오차 `1.591e-9`, 4타일 복소 WY `FP64` `8.88e-15`, `>=2-hop` 누수 항등 `0.0`, 최대 활성 캐시 `2`층],
  [`4`], [봉인 Val(`5MB`) 요인 분리 대조 무결성], [*`PASS`*], [원본 로그 ↔ JSON 6개 실험군 전 일치(`2.5302 → 2.4136 BPB`, 8층 역전파 격차 `49.30%` 압축, VRAM `2.31배` 절감)],
  [`5`], [`enwik8` `90MB` 바이트 정합성 및 온라인 무누수], [*`PASS`*], [R23 대조군과 학습 `89,985,024 B`·평가 `4,976,640 B` 동일, `advance_state=False` 선예측·선채점 후 갱신(누수 `0%`)],
  [`6`], [백서 수치 정밀도 및 잔여 한계 투명 고지], [*`PASS`*], [소수점 넷째 자리 전 일치, 장거리 서브셋(`+0.0106/+0.0230`) 및 고메모리 `TBPTT-256` 격차 숨김없이 고지],
)
#v(3pt)

*차세대 온칩 SRAM 데이터플로우·광반도체 아키텍처 함의*: 전역 역전파는 층 `1 → D → 1` 왕복 동안 전 층 활성화 테이프를 외부 `HBM/GDDR` DRAM에 강제 적재하는 업데이트 잠금(#chip[Update Locking]) 병목을 겪는다. 반면 본 연구의 *시간 $O(1)$ 순방향 RTRL + 깊이 반경-1(`radius = 1`, `>=2-hop = 0.0`) 피질 스텐실*은 ① 외부 `HBM` 활성화 덤프 없는 *100% 온칩 `SRAM` 상주 학습*, ② 웨이퍼 스케일·3D 적층 타일 간 `1mm` 최근접 배선만으로 전 층이 멈춤 없이 다른 청크를 동시 학습하는 *비동기 공간 파이프라이닝*, ③ 복소 위상 간섭($e^(i phi)$)의 *마하-젠더 광간섭계(`MZI` 실리콘 포토닉스)* 직접 사상을 가능케 한다.
