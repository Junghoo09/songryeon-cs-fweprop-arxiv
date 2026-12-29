#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 14mm, left: 15mm, right: 15mm),
  footer: context [
    #set text(size: 8pt, fill: rgb("#555555"))
    송련(SongRyeon) R27 제6캠프 기술백서 — 사건 구동형 장거리 신용 할당(16K 돌파·65K 경계 규명) 및 93M B=1 CUDA-Graph 가속
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
  ]
)
#set text(font: ("Malgun Gothic", "Noto Sans CJK KR", "Arial"), size: 8.6pt, fill: rgb("#111111"), lang: "ko")
#set par(leading: 0.52em, justify: true)
#show table.cell: set par(justify: false)

#let r27fp = json("verify_r27_event_clocked_rtrl_fp64.json")
#let r27a = json("r27a_extreme_horizon_credit_arena.json")
#let r27b = json("r27b_93m_b1_kernel_fusion.json")
#let r1 = r27a.regimes.regime1_bottleneck_integration
#let r2 = r27a.regimes.regime2_associative_overwrite
#let m93 = r27b.modes_93m_b1_w64
#let ck93 = r27b.unconfounded_bf16sr_lion_checkpointing_bptt_horizon_scaling
#let fc(d) = [#str(d.mean_acc_pct)% #text(size: 7pt, fill: rgb("#555555"))[±#str(d.std_acc_pct)]]

#align(center)[
  #text(size: 13pt, weight: "bold")[
    송련(SongRyeon) R27 제6캠프 기술백서: 사건 구동형 복소 WY 순방향 RTRL(`Δ = 16,384` 돌파 및 `65,536` 경계 규명),\
    `93.0M B = 1` CUDA-Graph `13.8배` 커널 가속(`2,815 tok/s`), 및 옵티마이저 통일 대조군 감사
  ] \
  #v(2pt)
  #text(size: 8.2pt, fill: rgb("#444444"))[
    저자: 허정후 (독립 연구자) · 수리·실험·감사: 먹빛 · 2026-12-29 (`v3.5.0` / `0%` Autograd 검증)
  ]
]
#line(length: 100%, stroke: 0.7pt + rgb("#0f766e"))

*1. 제6캠프(`R27`) 착수 배경:* 직전 `R26`(`v3.4.0`) 적대적 감사에서 드러난 두 가지 핵심 약점을 정면 돌파했다. (1) `Δ >= 4,096` 스텝에서 벽시계 수동 지수 감쇠($0.999662^(16384) = 0.0039$)로 인해 모든 알고리즘이 찍기(`~12%`)로 전멸하던 한계, (2) `93.0M B = 1` 상주 개체가 메모리는 적지만 파이썬 실행 병목으로 `TBPTT-64` 대비 `2.2배` 느리고 에너지를 더 쓰던 약점(및 `AdamW` vs `Lion` 옵티마이저 혼란 변수).

*2. `Theorem R27-1` (사건 구동형 복소 WY 순방향 RTRL, `+0` 추가 파라미터) & `Theorem R27-2` (선택형 1차원 복소 SSM RTRL):*
벽시계 상수 감쇠 대신 쓰기 활동도 $beta_t$에 비례해 주관적 시계가 흐르는 **사건 구동형 복소 유지율** $lambda_t = exp((-kappa_h + i omega_h) beta_t)$를 도입했다. 평온한 배경 구간($beta_t -> 0$)에서는 $|lambda_t| -> 1$, $"arg"(lambda_t) -> 0$, 하우스홀더 소거 $(I - beta_t k_t k_t^H) -> I$, 청크 전파자 $A_c -> I_(d_k)$가 극한에서 항등 등거리 사상으로 수렴하여 **과거 원문 재생 없이 수만 스텝의 평온 구간 동안 기억과 기울기 흔적의 수동 감쇠를 대폭 억제**한다. 청크 내부 로그 누적합 $g_t = sum_(r<=t) nu_h beta_r$에 대한 $O(C)$ 역누적합 수반 연산과 창 경계 시계 주입항을 유도하여 `100%` Autograd BPTT 대비 **`FP64` 최대 오차 #raw(str(calc.round(r27fp.theorem_r27_1_event_clocked_complex_wy_rtrl.coupled_complex_0_extra_params.max_grad_abs_err_fp64 * 1e15, digits: 2)) + "e-15")**(`Theorem R27-2` 1차원 선택형 SSM RTRL: `1.42e-14`)를 검증했고, `16,384` 스텝 뒤 $t=0$ 순수 인과 신호 생존율을 `R26`(`0.282%`) 대비 **`55.81%`(`197.9배`)**로 끌어올렸다.

#table(
  columns: (24%, 6%, 8.8%, 8.8%, 8.8%, 8.8%, 8.8%, 8.8%, 8.8%, 8.4%),
  inset: 3.3pt,
  align: (left, center, right, right, right, right, right, right, right, right),
  stroke: 0.45pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 6 or row == 7 { rgb("#EEF6F0") } else { white },
  table.header(
    [*알고리즘 (`W=64`, 3시드 평균)*], [*재생*],
    [*R-I 1K*], [*R-I 4K*], [*R-I 16K*], [*R-I 65K*],
    [*R-II 1K*], [*R-II 4K*], [*R-II 16K*], [*65K VRAM*],
  ),
  [`1. Frozen-Write TTT` (단순인출)], [X],
    fc(r1.Delta_1024.Frozen_Write_EventClocked_TTT), fc(r1.Delta_4096.Frozen_Write_EventClocked_TTT),
    fc(r1.Delta_16384.Frozen_Write_EventClocked_TTT), fc(r1.Delta_65536.Frozen_Write_EventClocked_TTT),
    fc(r2.Delta_1024.Frozen_Write_EventClocked_TTT), fc(r2.Delta_4096.Frozen_Write_EventClocked_TTT),
    fc(r2.Delta_16384.Frozen_Write_EventClocked_TTT), [#str(r1.Delta_65536.Frozen_Write_EventClocked_TTT.peak_vram_mib)M],
  [`2. Stateful TBPTT-64` (사건시계)], [X],
    fc(r1.Delta_1024.Stateful_TBPTT64_EventClocked), fc(r1.Delta_4096.Stateful_TBPTT64_EventClocked),
    fc(r1.Delta_16384.Stateful_TBPTT64_EventClocked), fc(r1.Delta_65536.Stateful_TBPTT64_EventClocked),
    fc(r2.Delta_1024.Stateful_TBPTT64_EventClocked), fc(r2.Delta_4096.Stateful_TBPTT64_EventClocked),
    fc(r2.Delta_16384.Stateful_TBPTT64_EventClocked), [#str(r1.Delta_65536.Stateful_TBPTT64_EventClocked.peak_vram_mib)M],
  [`3. Online LRU` (Zucchet'23 확장)], [X],
    fc(r1.Delta_1024.Online_LRU_LongHorizon), fc(r1.Delta_4096.Online_LRU_LongHorizon),
    fc(r1.Delta_16384.Online_LRU_LongHorizon), fc(r1.Delta_65536.Online_LRU_LongHorizon),
    fc(r2.Delta_1024.Online_LRU_LongHorizon), fc(r2.Delta_4096.Online_LRU_LongHorizon),
    fc(r2.Delta_16384.Online_LRU_LongHorizon), [#str(r1.Delta_65536.Online_LRU_LongHorizon.peak_vram_mib)M],
  [`4. Selective 1D SSM RTRL` (R27-2)], [X],
    fc(r1.Delta_1024.Selective_1D_SSM_OnlineRTRL), fc(r1.Delta_4096.Selective_1D_SSM_OnlineRTRL),
    fc(r1.Delta_16384.Selective_1D_SSM_OnlineRTRL), fc(r1.Delta_65536.Selective_1D_SSM_OnlineRTRL),
    fc(r2.Delta_1024.Selective_1D_SSM_OnlineRTRL), fc(r2.Delta_4096.Selective_1D_SSM_OnlineRTRL),
    fc(r2.Delta_16384.Selective_1D_SSM_OnlineRTRL), [#str(r1.Delta_65536.Selective_1D_SSM_OnlineRTRL.peak_vram_mib)M],
  [`5. 송련 R26` (벽시계 수동감쇠)], [X],
    fc(r1.Delta_1024.SongRyeon_R26_Passive_Decay), fc(r1.Delta_4096.SongRyeon_R26_Passive_Decay),
    fc(r1.Delta_16384.SongRyeon_R26_Passive_Decay), fc(r1.Delta_65536.SongRyeon_R26_Passive_Decay),
    fc(r2.Delta_1024.SongRyeon_R26_Passive_Decay), fc(r2.Delta_4096.SongRyeon_R26_Passive_Decay),
    fc(r2.Delta_16384.SongRyeon_R26_Passive_Decay), [#str(r1.Delta_65536.SongRyeon_R26_Passive_Decay.peak_vram_mib)M],
  [*`6. 송련 R27-Sk4`* (사건시계 $m=4$)], [*X*],
    fc(r1.Delta_1024.SongRyeon_R27_EventClocked_Sk4), fc(r1.Delta_4096.SongRyeon_R27_EventClocked_Sk4),
    fc(r1.Delta_16384.SongRyeon_R27_EventClocked_Sk4), fc(r1.Delta_65536.SongRyeon_R27_EventClocked_Sk4),
    fc(r2.Delta_1024.SongRyeon_R27_EventClocked_Sk4), fc(r2.Delta_4096.SongRyeon_R27_EventClocked_Sk4),
    fc(r2.Delta_16384.SongRyeon_R27_EventClocked_Sk4), [*#str(r1.Delta_65536.SongRyeon_R27_EventClocked_Sk4.peak_vram_mib)M*],
  [*`7. 송련 R27-Exact`* (사건시계)], [*X*],
    fc(r1.Delta_1024.SongRyeon_R27_EventClocked_Ex), fc(r1.Delta_4096.SongRyeon_R27_EventClocked_Ex),
    fc(r1.Delta_16384.SongRyeon_R27_EventClocked_Ex), fc(r1.Delta_65536.SongRyeon_R27_EventClocked_Ex),
    fc(r2.Delta_1024.SongRyeon_R27_EventClocked_Ex), fc(r2.Delta_4096.SongRyeon_R27_EventClocked_Ex),
    fc(r2.Delta_16384.SongRyeon_R27_EventClocked_Ex), [*#str(r1.Delta_65536.SongRyeon_R27_EventClocked_Ex.peak_vram_mib)M*],
  [`8. Checkpointing BPTT` (재생)], [O],
    fc(r1.Delta_1024.Checkpointing_BPTT_EventClock), fc(r1.Delta_4096.Checkpointing_BPTT_EventClock),
    fc(r1.Delta_16384.Checkpointing_BPTT_EventClock), fc(r1.Delta_65536.Checkpointing_BPTT_EventClock),
    fc(r2.Delta_1024.Checkpointing_BPTT_EventClock), fc(r2.Delta_4096.Checkpointing_BPTT_EventClock),
    fc(r2.Delta_16384.Checkpointing_BPTT_EventClock), [#str(r1.Delta_65536.Checkpointing_BPTT_EventClock.peak_vram_mib)M],
)
#text(size: 7.6pt, fill: rgb("#444444"))[
  *표 1 각주:* 8지선다 찍기 = `12.5%`. 지면상 생략된 `R-II 65K` 열은 JSON에 수록되어 있으며 무재생 7종 모두 `8.51~11.72%`, 재생 `Checkpointing` `14.82%`로 4절 한계에 명시함. 온라인 VRAM은 호스트 RAM에서 1창(`64`토큰)씩 스트리밍한 순수 GPU 상주 메모리임.
]

#image("r27_fig1_extreme_horizon_1k_to_65k.png", width: 100%)

*3. `93.0M B = 1` 상주 개체 `13.8배` 커널 가속 및 옵티마이저 완전 통일(`BF16-SR + Lion`) 공정 감사 (`R27-B`):*
중복 FFN/WY 역방향 연산과 `t.cat` 가중치 복사를 제거하고 8층 전체 스윕을 단일 **`torch.cuda.CUDAGraph`**로 포획한 결과(`93M`에서는 창 경계 `Ephs` 생략), `R27 Fused Mk`(`Zv + Mk`, 할당 `674.0` / 그래프풀 `734 MiB`)의 온라인 학습 속도가 `203.8` $->$ **`~2,815 tok/s`(`~13.8배` 가속)**로 치솟고 하드웨어 `NVML` 에너지가 `285.2` $->$ **`~51.7 mJ/tok`(`~5.5배` 절감)**으로 감소했다(사건시계 `R27-1` `m_g=4` 16배 압축 게이트 + `Mk`를 8층 전체에 켠 `EventGate-Sk4`: 할당 `889.8` / 풀 `966 MiB`, **`~2,474 tok/s`**). 또한 `TBPTT-64`(할당 `829.3` / 풀 `916 MiB`)와 `Checkpointing BPTT`에도 **동일한 `BF16-SR + 1-State Lion`**을 부여해 옵티마이저 변수를 제거한 결과, `Fused Mk`는 `64`스텝 너머 장님인 `TBPTT-64` 대비 메모리를 `18.7%` 덜 쓰며 속도·전력 차이를 `~20%` 내로 좁혔고, 장거리 학습이 가능한 `Checkpointing BPTT`(`L=65,536`에서 `4,872.1 MiB`, `3.59 ms/tok`) 대비 **메모리 `5.5~7.2배` 절감 + 속도 `9~10배` 우위**를 실증했다.

#let cb_mib(v) = raw(str(v) + " MiB")
#let cb_ms(v) = raw(str(v) + " ms")
#let cb_tps(v) = raw(str(v) + "/s")
#let cb_mj(v, d) = raw(str(calc.round(v, digits: d)) + " mJ/t")
#table(
  columns: (33%, 11%, 11%, 12%, 12%, 11%, 10%),
  inset: 3.5pt,
  align: (left, right, right, right, right, right, center),
  stroke: 0.45pt + rgb("#CCCCCC"),
  fill: (_, row) => if row == 0 { rgb("#ECEFF1") } else if row == 3 or row == 4 { rgb("#EEF6F0") } else { white },
  table.header(
    [*`92.98M` (`8L, d=1024, B=1, W=64`) 실행 모드*], [*할당 VRAM*], [*지연시간*], [*처리량*], [*NVML 에너지*], [*L=65K VRAM*], [*장거리 신용*],
  ),
  [`Infer BF16` (추론 전용, CUDAGraph)], cb_mib(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").peak_vram_mib), cb_ms(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").ms_per_tok), cb_tps(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").tok_per_sec), cb_mj(m93.at("0b_Infer_BF16_FastWeight_CUDAGraph").gross_mj_per_tok, 2), [`256.5 MiB`], [없음],
  [`송련 R26 UltraSlim` (Camp 5 Eager)], cb_mib(m93.at("1_R26_UltraSlim_Eager_Baseline").peak_vram_mib), cb_ms(m93.at("1_R26_UltraSlim_Eager_Baseline").ms_per_tok), cb_tps(m93.at("1_R26_UltraSlim_Eager_Baseline").tok_per_sec), cb_mj(m93.at("1_R26_UltraSlim_Eager_Baseline").gross_mj_per_tok, 2), [`663.9 MiB`], [`O(1)` Mk],
  [*`송련 R27 Fused Mk` (CUDAGraph)*], [*#cb_mib(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").peak_vram_mib)*], [*#cb_ms(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").ms_per_tok)*], [*#cb_tps(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").tok_per_sec)*], [*#cb_mj(m93.at("3_R27_Fused1Pass_Mk_CUDAGraph").gross_mj_per_tok, 2)*], [*`674.0 MiB`*], [*`O(1)` Zv+Mk*],
  [*`송련 R27 EventGate-Sk4` (CUDAGraph)*], [*#cb_mib(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").peak_vram_mib)*], [*#cb_ms(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").ms_per_tok)*], [*#cb_tps(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").tok_per_sec)*], [*#cb_mj(m93.at("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph").gross_mj_per_tok, 2)*], [*`889.8 MiB`*], [*`O(1)` R27-1*],
  [`송련 R27 Event+Top2-Ek` (풀 4,804M)], cb_mib(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").peak_vram_mib), cb_ms(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").ms_per_tok), cb_tps(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").tok_per_sec), cb_mj(m93.at("5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph").gross_mj_per_tok, 2), [`4,011.5 MiB`], [`R27-1+m2Ek`],
  [`공정 TBPTT-64` (`BF16-Lion` CUDAGraph)], cb_mib(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").peak_vram_mib), cb_ms(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").ms_per_tok), cb_tps(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").tok_per_sec), cb_mj(m93.at("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph").gross_mj_per_tok, 2), [`829.3 MiB`], [*0% (불가)*],
  [`공정 Checkpointing BPTT` (`BF16-Lion`)], cb_mib(ck93.L_64.peak_vram_mib), cb_ms(ck93.L_65536.ms_per_tok), [`~280/s`], [`~200 mJ/t(추정)`], [*#cb_mib(ck93.L_65536.peak_vram_mib)*], [`O(L)` 재생],
)

#image("r27_fig2_93m_b1_cudagraph_and_unconfounded_tbptt.png", width: 100%)

*4. 투명하게 공개하는 한계:* (1) 동일한 `BF16-Lion + CUDAGraph` 조건에서 `64`토큰 단기 창만 학습할 때는 `TBPTT-64`가 여전히 `1.17~1.24배` 빠르고 전력을 덜 쓴다(단, `>64`스텝 신용 할당 불가). (2) 비지도 국소 진폭 놀람 채널($s_t$)을 제거한 순수 맹목 선형 게이트 콜드스타트(`Δ = 4,096` 보조 진단: 온라인 `8.75%`, `Checkpointing` `16.25%`)에서는 초기 미분류 잡음 누적($"SNR" prop 1/sqrt(Delta)$)으로 단기 예산 내 학습이 어렵다. (3) `Regime I` `Δ = 16,384`까지는 무재생 `82.32 ± 8.87%`(`R27-Exact`)로 완파했으나, `Δ = 65,536`(`2,800`창 = 약 `2.7`회 지연 주기)에서는 샘플 부족으로 부분적 우위(`R27` `22.22%`, `Selective 1D SSM` `27.08%` vs 찍기 `12.5%`)에 머물며, `Regime II`(좁은 $d_k=8$ 내 6개체 덮어쓰기) 역시 `Δ = 1,024`(`98.69%`) · `Δ = 4,096`(`65.69%` vs 1D SSM `13.87%`)까지 돌파한 뒤 `Δ >= 16,384`(`14.82%` / `11.72%`)에서는 초기 다중 열쇠 충돌 감쇠로 미해결 경계로 남는다 (`Checkpointing`은 $O(Delta)$ 시간 제한상 `stride` 간격 갱신 및 `65K` `n=2`시드로 측정됨).
