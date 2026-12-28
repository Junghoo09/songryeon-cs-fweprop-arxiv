#set page(
  paper: "a4",
  margin: (top: 13.5mm, bottom: 14.5mm, left: 14mm, right: 14mm),
  footer: context [
    #set text(font: "Malgun Gothic", size: 7.6pt, fill: rgb("#5c635d"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cfc8b8"))
    #v(2pt)
    #grid(
      columns: (1fr, auto),
      [송련(松鍊) Round 25 & Control-B 기술 백서: 93M 이중-O(1) 확장(1.4507 BPB) 및 상태유지 TBPTT-96 인과 분해 · 허정후 (2026-12-28)],
      [#counter(page).display("1 / 1", both: true)]
    )
  ]
)

#set text(
  font: ("Malgun Gothic", "Segoe UI"),
  size: 8.8pt,
  fill: rgb("#1a211b"),
  lang: "ko"
)

#set par(
  leading: 0.56em,
  justify: true
)

#show heading.where(level: 1): it => block(
  above: 9pt,
  below: 4.5pt,
  breakable: false,
  grid(
    columns: (3.5pt, 1fr),
    column-gutter: 6.5pt,
    rect(width: 3.5pt, height: 12.5pt, fill: rgb("#0f766e"), radius: 1pt),
    align(horizon, text(size: 10.6pt, weight: "bold", fill: rgb("#132a28"), it.body))
  )
)

#let chip(body) = box(
  fill: rgb("#eef6f5"),
  stroke: 0.4pt + rgb("#b9d8d4"),
  inset: (x: 3.2pt, y: 0.9pt),
  outset: (y: 1.2pt),
  radius: 2pt,
  text(font: ("Consolas", "Malgun Gothic"), size: 7.9pt, fill: rgb("#0f5e58"), body)
)

#block(
  width: 100%,
  fill: rgb("#f6fbfa"),
  stroke: 0.8pt + rgb("#0f766e"),
  radius: 4pt,
  inset: (x: 11pt, y: 8.5pt),
  [
    #text(size: 7.9pt, weight: "bold", fill: rgb("#7c3aed"))[SONGRYEON RESEARCH MONOGRAPH · ROUND 25 (CAMP 4) & REVIEWER CONTROL-B CAUSAL AUDIT]
    #v(2pt)
    #text(size: 12.6pt, weight: "bold", fill: rgb("#102624"))[창 융합 결합법칙 RTRL(#chip[Theorem R25-1]) 기반 93.0M 이중-O(1) 확장(#chip[1.4507 BPB])과 상태 유지 절단 역전파(#chip[Control B: Stateful TBPTT-96]) 대조를 통한 완전 인과 분해]
    #v(2pt)
    #text(size: 8.2pt, fill: rgb("#3c463e"))[
      저자: 허정후 (송련 연구소) · 연산 검증: NVIDIA GeForce RTX 5080 (16GB GDDR7) · 아카이브: Atlas · 일자: 2026-12-28 · 독립 적대적 감사: 4 / 4 PASS
    ]
  ]
)

#v(3.5pt)

#block(
  width: 100%,
  fill: rgb("#eef7f6"),
  stroke: (left: 3pt + rgb("#0f766e"), rest: 0.4pt + rgb("#b5dad5")),
  inset: (x: 9.5pt, y: 6.5pt),
  radius: (right: 3pt),
  [
    #text(weight: "bold", fill: rgb("#0f766e"))[초록 (Executive Summary)] — 본 백서는 제3캠프(#chip[R24]) 직후 제기된 두 가지 핵심 질문—① 동일 `11 GiB` 이하 메모리 예산에서 이중-$O(1)$ 송련 엔진의 체급을 4배(`92.98M`) 확장하면 `enwik8` 압축률이 어디까지 도달하는가, ② `R24`의 `BP-96` 추월(`1.6215 < 1.6501`)에서 이전 창 상태 이월(`carry_state`) 효과를 통제한 `Stateful TBPTT-96`(#chip[Control B])과 비교하면 순수 깊이 신용 격차는 얼마인가—에 대한 실험적 해답을 기록한다. 첫째, 행렬 곱셈 결합법칙으로 순방향 값 민감도 갱신 행렬을 $(64 times d) -> (64 times 64)$로 축소하는 *정리 R25-1* (#chip[FP64] 오차 *Z: 1.34e-15, gWv: 7.11e-15*, `Z` 갱신 *3.61배* 가속)과 #chip[BF16] 텐서코어 투영 병합을 통해 *92,984,448 파라미터*(`8L, d=1024, dk=64`) 모델을 바이트 고정 *8,441.31 MiB*(동일 모델 `TBPTT-256` `19,577.9 MiB` 대비 `2.32배` 절감, `23.42M` `TBPTT-256` `11,258.1 MiB` 대비 `25.0%` 절감)로 완주하여 공식 `5MB` 테스트셋 *동결 1.5322 BPB / 온라인 1.4507 BPB*를 달성했다. 둘째, 동료 심사에서 제안된 #chip[Control B: Stateful TBPTT-96] 실행 결과 *4,168.64 MiB*에서 *동결 1.4563 / 온라인 1.3642 BPB*를 기록하여 무상태 `BP-96` 대비 `R24`의 우위에 상태 유지 유무가 교란 변수로 작용했음을 투명하게 확증함과 동시에, `carry_state=True` 동일 통제 하에서 전역 깊이 테이프 없는 반경-1 스텐실이 `0-Hop → 8-Hop` 순수 깊이 격차의 *53.4~53.8%*(`R24`) 및 *76.4~78.8%*(`R25`)를 해소함을 정밀 분리했다.
  ]
)

= 1. 정리 R25-1: 창 융합 결합법칙 순방향 RTRL 가속 및 93.0M 체급 캘리브레이션

+ *정리 R25-1 (결합법칙 재괄호화에 의한 무근사 연산자 축소)*: 폭 $d = 1024$, 헤드 차원 $d_k = 64$, 타일 크기 $C = 64$에서 기존 순방향 값 민감도 갱신 $U_Z = T_("inv") (X_("in") - lambda_("pow1") K Z_("cur")^T) in CC^(C times d)$ 및 $Z_("next") = lambda_C Z_("cur") + U_Z^T "diag"(lambda_("end") dot.o beta) overline(K)$는 $(64 times 1024)$ 복소 중간 텐서와 헤드 복제 할당을 요구한다. 반면 우측 유효 쓰기 커널 $W_("eff") := T_("inv")^T (lambda_("end") dot.o beta dot.o overline(K)) in CC^(64 times 64)$(`16배` 축소)와 타일 감쇠 행렬 $A_c := lambda_C I_(64) - (lambda_("pow1") dot.o K_c)^T W_("eff", c) in CC^(64 times 64)$를 먼저 계산해 $n_c = 4$개 타일 역방향 접기 커널 $tilde(W)_c = W_("eff", c) A_(c+1) dots A_3$로 합치면, 4타일 전체 갱신이 단일 실수 텐서코어 행렬곱 $Z_4 = Z_0 (A_0 A_1 A_2 A_3) + X_(0..256)^T tilde(W)_(0..256)$과 항등적으로 일치한다 (#chip[FP64] 아카이브 검증 오차 *Z: 1.3415e-15, gWv: 7.1054e-15*, `RTX 5080` 복소 `Z` 마이크로벤치마크 *17.06ms → 4.73ms*, *3.61배* 가속).
+ *봉인 검증셋(`count = 95,000,000`) 폭 대 깊이 검증*: 반경-1(`radius = 1`, `>=2-hop == 0.0`, `10L` `dk=64` 기동 감사 `L1→L0 = 1.763e-2`, `L2..L9→L0 = 0.0`) 국소 스텐실 구조에서는 12층 심화 모델(`106.65M`, `d=896`: `Val_5MB = 2.4121 BPB`, `350.0s`)보다 *8층 폭·기억판 확장 모델*(`92.98M`, `8L, d=1024, H=16, dk=64`: *2.4010 BPB*, `230.9s`, `1.52배` 고속)이 우월하여 본선 체급으로 확정되었다.

= 2. Hutter Prize enwik8 9,000만 바이트 6종 완전 인과 대조 (R23..R25 & Controls A, B, D)

동일 코퍼스 정렬($B = 48$, $"lcm"(256, 96) = 768$, 학습 *89,985,024 B* / 공식 테스트 *4,976,640 B* · 장거리 *2,039,057 B*) 하에서 측정한 6종 완주 결과는 다음과 같다.

#v(2pt)
#table(
  columns: (2.15fr, 0.72fr, 0.78fr, 0.98fr, 0.98fr, 0.78fr, 0.85fr, 0.85fr, 0.88fr, 0.88fr),
  inset: (x: 3.2pt, y: 3.5pt),
  align: (left, center, center, center, center, center, center, center, center, center),
  stroke: 0.4pt + rgb("#b9cbc8"),
  fill: (_, row) => if row == 0 { rgb("#dcebe9") } else if row == 4 { rgb("#dff4ef") } else if row == 5 { rgb("#ede9fe") } else { rgb("#fcfefe") },
  [*실험군 (90MB 단일 패스)*], [*파라미터*], [*W / 이월*], [*깊이 / AG*], [*피크 VRAM*], [*시간*], [*Test 동결*], [*동결 장거리*], [*Test 온라인*], [*온라인 장거리*],
  [`SongRyeon R23`], [`23.42M`], [`256 / O`], [`0-Hop / 0%`], [`3,868.8 MiB`], [`42.1m`], [`1.8140`], [`2.0739`], [`1.7311`], [`2.0095`],
  [`Ctrl-A: Stateless BP-96`], [`23.42M`], [`96 / X`], [`8-Hop / 100%`], [`4,283.7 MiB`], [`57.1m`], [`1.6501`], [`1.8794`], [`1.5473`], [`1.7900`],
  [`Method C: SongRyeon R24`], [`23.42M`], [`256 / O`], [`1-Hop / 0%`], [`4,293.9 MiB`], [`52.1m`], [`1.6215`], [`1.8900`], [`1.5352`], [`1.8130`],
  [*`Method R25: SongRyeon 93M`*], [*`92.98M`*], [*`256 / O`*], [*`1-Hop / 0%`*], [*`8,441.3 MiB`*], [*`85.9m`*], [*`1.5322`*], [*`1.8187`*], [*`1.4507`*], [*`1.7408`*],
  [*`Ctrl-B: Stateful TBPTT-96`*], [`23.42M`], [`96 / O`], [`8-Hop / 100%`], [`4,168.6 MiB`], [`55.2m`], [*`1.4563`*], [*`1.7195`*], [*`1.3642`*], [*`1.6281`*],
  [`Ctrl-D: Stateful TBPTT-256`], [`23.42M`], [`256 / O`], [`8-Hop / 100%`], [`11,258.1 MiB`], [`29.6m`], [`1.4265`], [`1.7113`], [`1.3600`], [`1.6409`],
)
#v(2pt)

#figure(
  image("../assets/fig10_r25_6arm_causal_matrix.png", width: 100%),
  caption: [좌: 6종 전체 `enwik8` `90MB` 단일 패스 학습 궤적 (`R23..R25` 및 대조군 `A, B, D`). 우: 공식 `5MB` 테스트셋(`4,976,640 B`) 동결 및 엄밀 인과 온라인(`Prequential Online`) 최종 비교.]
)

#figure(
  image("../assets/fig11_r25_depth_closure_and_vram.png", width: 100%),
  caption: [좌: 상태 이월(`carry_state = True`) 동일 통제 하의 순수 깊이 신용 격차 해소율 (`1-Hop` `R24` `53.4%` → `93M` `R25` `76.4%`). 우: `B=48, W=256` 고체급 스트리밍 피크 VRAM (`93M/107M`에서 `TBPTT-256`은 `16 GiB` 물리 VRAM 초과, `R25`는 `8.44~8.55 GiB` 유지).]
)

= 3. 투명한 과학적 인과 분해 및 학술적 결론

+ *동료 심사 가설 검증 (`Control A → Control B` 상태 이월 효과 분리)*: `BP-96`에 상태 이월(`S.detach()`)을 허용한 #chip[Control B: Stateful TBPTT-96] 이 `4,168.6 MiB`에서 동결 *1.4563* / 온라인 *1.3642 BPB*를 기록하며 `TBPTT-256`(`1.4265 / 1.3600`)에 근접했다. 이는 ① `enwik8` 자연어 바이트 압축의 문맥 의존성 대다수가 `96`바이트 이내 단거리 구문과 상태 이월 자체만으로 포착됨을 뜻하며, ② `R24`(`1.6215 / 1.5352`)가 무상태 `BP-96`(`1.6501 / 1.5473`)을 앞선 결과에는 상태 유지 유무가 교란 변수로 포함되었음을 정직하게 입증한다.
+ *무교란(`carry_state = True` 통제) 순수 깊이 국소 학습의 정량적 성취*: 상태 이월을 모두 `True`로 고정한 정면 대조에서, 전역 깊이 테이프 없는 반경-1 스텐실(`<= 2`개 활성 층 캐시, `>=2-hop == 0.0`)은 `0-Hop`(`R23`: `1.8140 / 1.7311`) 대 `8-Hop`(`Control B`: `1.4563 / 1.3642`) 순수 다층 역전파 격차의 *53.8%*(동결) / *53.4%*(온라인)를 추가 파라미터 `+0`개로 해소했고(`R24`, 동일 `23.42M`·`~4.2 GiB` 조건), `11 GiB`(`Control D`) 이하 메모리 상한 안에서 폭과 헤드 기억판(`dk=64`)을 확장한 `R25`(`92.98M`, `8,441.3 MiB` 상수; `Control B` 대비 `2.02배` VRAM·`1.55배` 시간 투입)가 이를 *78.8%*(동결 `1.5322`) / *76.4%*(온라인 `1.4507`)까지 끌어올렸다 (`seed=2028` 단일 시드, `R25` 훈련 2D 투영 `BF16`·마스터/평가 `FP32`).
+ *장기 인과(`L = 836`) 대 단거리 구문 밀집(`enwik8`)의 상보적 지도 확립*: 창 경계 너머(`>64..836` 스텝)의 신용 할당이 필수적인 잠금 `L = 836` 무힌트 회상(`R23-A`)에서는 `Stateful TBPTT-64`(`carry_state = True`)가 *65.83%*로 붕괴하고 송련 순방향 `RTRL`이 *95.52%*(`+29.69%p`)로 승리하는 반면, `<96`바이트 단거리 구문 밀도와 8층 동시 조소(`19,528`회 갱신)가 지배적인 `enwik8`에서는 `8-Hop` `Stateful TBPTT-96`이 `0.076~0.087 BPB`(`R25` 대비) 우위를 유지한다. 또한 본 엔진은 PyTorch `Autograd` `0%` 및 시간·깊이 전역 테이프 `0%`의 이중-$O(1)$ 구조를 가지되 창·인접 블록 내부에서는 닫힌해 수반/전치 연산(`T_inv^H`, `W^T`)을 사용하므로 *전역 테이프 없는 이중-O(1) 반경-1 국소 스텐실 및 순방향 RTRL*로 엄밀히 정의된다.
