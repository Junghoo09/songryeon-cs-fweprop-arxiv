import json
from pathlib import Path
root=Path('../..')
d=json.loads((root/'results/results_round10b_graft.json').read_text(encoding='utf8'))
def mean(a,metric='test',ep=5):return d[a][metric]['epochs'][ep-1]['mean']
def perseed(a,metric='test',ep=5):return d[a][metric]['epochs'][ep-1]['values']
def fseq(values):return ' | '.join(f'{x:.4f}' for x in values)
def pct(x):return f'{100*x:.2f}%'
lines=[]
p=lines.append
p(f"""# SongRyeon Round 10B · 원본 신경망에 이식한 결과

## 결론
* **장기 기억 이식은 실패했다.** 같은 836토큰 원시 입력에서 원본은 {d['mk']['hits']}/1,920 ({pct(d['mk']['acc']['mean'])}), 이식 후는 {d['graft']['hits']}/1,920 ({pct(d['graft']['acc']['mean'])})였다. R10의 100%는 별도 구조의 점수다.
* **PTB에서 평균 급등 빈도는 줄었지만 시드 9 급등은 남았다.** 2단계 Bregman 잡음 학습과 잡음 평가의 5에폭 평균은 {mean('front0','noisy_test'):.4f} → {mean('front1','noisy_test'):.4f} BPC였다. 무잡음 1단계의 결과는 {mean('clean0'):.4f} → {mean('clean1'):.4f}였다. 두 조건 모두 과거 1.9384를 밑돌지 못했다. BPC는 낮을수록 좋다.
* 연속 전환의 제어군에서 학습을 켠 효과는 PTB 진입 시 {d['stream11']['gain1']['mean']:+.4f}, 셰익스피어 복귀 시 {d['stream11']['gain2']['mean']:+.4f} BPC였다. 이득은 OFF−ON이다. 유한 시간 실험이며 24시간 동작과 실칩을 검증하지 않았다.

[잠금 계획](experiments/round10b/PLAN.md) · [심판](experiments/round10b/judge10b.py) · [심판 해시](experiments/round10b/locked.sha256) · [결과 JSON](results/results_round10b_graft.json) · [공개 파일 해시](round10b_release.sha256)

## 1. 연상 기억
Round9RecallSolver의 t1, t2, 학습형 fw_Wk, 4×16×16 빠른 가중치 S, 공간 PC, Adam과 추론 경로를 유지했다. 생성기가 내놓은 정수 토큰을 순서대로 처리한다. 선수와 심판 모두 사건 단위 분할·태그 판독·외부 사전이 없다. 메모리 조건은 R9 원본과 같은 이상 조건이다. 중간 질문이 0개이며 같은 키의 잡음은 허용한다. 훈련 900회 × 32건, 최종 평가 12회 × 32건/시드다. 5시드의 분모는 1,920건이다.

|시드|원본 정답/384|이식 정답/384|차이 %p|원본 덮어쓰기|이식 덮어쓰기|
|---|---|---|---|---|---|""")
for a,b in zip(d['raw']['mk'],d['raw']['graft']):
    p(f"|{a['seed']}|{a['correct']}|{b['correct']}|{(b['correct']-a['correct'])/3.84:+.2f}|{a['overwrite'][0]}/{a['overwrite'][1]}|{b['overwrite'][0]}/{b['overwrite'][1]}|")
p(f"""
평균 차이 {100*d['recall_delta']['mean']:+.2f}%p. 시드별 차이 표본 표준편차 {100*d['recall_delta']['sd']:.2f}%p, 사후 양측 부호 반전 p={d['recall_delta']['two_sided_signflip']:.4f}. 5쌍의 가능한 부호는 32가지다. 과거 Full BPTT 82.61%는 저장된 대조값이다. 이번 실험에서는 BPTT를 실행하지 않았다.

[이식 코드](experiments/round10b/graft10b.py)는 기존 M_k 4096개를 헤드마다 4방향의 16×16 순방향 민감도로 교체한다. 각 헤드의 키 행렬에서 대각·순환 이동을 정규화한 직교 방향 두 개와 쓰기·감쇠를 함께 조절하는 첫 문맥 유닛의 t1_ba, t1_bu 두 개를 추적했다. 이 방향들의 기존 단기 기여는 교체하고, 다른 키 방향은 직전 쓰기 근사만 쓴다. 학습형 키에 약한 행 직교 정규화도 더했다.

각 방향의 E는 γE − η(Ek)kᵀ와 새 쓰기의 미분을 더해 갱신한다. 키 변화 δk의 주입은 η[(v−Sk)δkᵀ−(Sδk)kᵀ]다. 키 이외의 두 방향에는 δγ S + δη(v−Sk)kᵀ가 들어간다. FP64 국소 방향 미분 및 정규화 검증 최대 오차 {max(d['gate0']['errors']):.3g}. 터미널 신용을 고정한 수식 검증이며 전체 네트워크 기울기 일치를 뜻하지 않는다. 두 조건 모두 R9 장부 기준 39,386개 스칼라다. 기존 M_k가 넓게 근사했던 방향을 잃은 것이 가능한 원인이다. 정규화·방향 제한·상위층 전달을 묶어서 바꿨으므로 원인을 하나로 분리할 수 없다.

## 2. PTB 5에폭
동일한 Round9UnifiedLMSolver 1,907,464 파라미터, 순환층 320/320, 빠른 가중치 4×48×48, 너비 552인 공간층 3개다. 해시 언어 모델을 쓰지 않았다. R9 PTB 학습 배열 1,115,394바이트, 배치 32, 문맥 64, 매 에폭 545회, 같은 시드 순열과 마지막 소배치를 사용했다. 테스트 분모는 에폭·시드당 119,936자다.

* **기존 무잡음 설정**은 R9 PTB의 실제 코드대로 1단계 Adam이다. R9의 모든 시드가 검증에서 고른 .0015를 고정하고 탐색은 반복하지 않았다. 과거 3에폭 1.9384와 BPTT 1.8612는 이력값이다.
* **요청한 잡음 설정**은 R9 frontier의 2×24틱 Bregman, β=.20, Lion .00055, 원본 감쇠 .005, 동적 상태 잡음 σ=.02, 고정 피드백 비대칭 σ=.10이다. 주입기의 RMS 하한은 .25다. 훈련 조건별 제어 전후만 직접 비교한다.
* **제어**는 같은 최적화기와 모멘텀을 유지하고 학습률을 시작값의 20%까지 코사인 감쇠하며 행렬의 분리형 가중치 감쇠를 .01로 둔다. 시드별 튜닝이나 최저 에폭 선택을 하지 않았다.

|훈련/평가|제어|1|2|3|4|5|급등/20|
|---|---|---|---|---|---|---|---|""")
groups=[('clean','test','무잡음/무잡음'),('front','test','잡음/무잡음'),('front','noisy_test','잡음/잡음')]
for a,key,label in groups:
    for i in (0,1):
        z=d[a+str(i)][key]
        p(f"|{label}|{['기존','제어'][i]}|{fseq([e['mean'] for e in z['epochs']])}|{len(z['spikes'])}/20|")
p("""
급등은 직전 에폭보다 테스트 손실이 0.25 BPC 초과 상승한 경우다. R9의 시드 9는 1.8961 → 2.4271이었다. 이 재실행에서는 1.8961 → 3.8131로 사건이 재현됐으나 값은 달랐다. 제어 후에도 1.9029 → 4.3142였고 잡음 평가에서는 3.5495 → 6.4074였다. 작은 초기 수치 차이가 관측됐으나 이후 궤적이 갈라진 원인을 특정하지 못했다.

|5에폭 BPC|7|8|9|10|11|평균|중앙값|
|---|---|---|---|---|---|---|---|""")
for a,key,label in groups:
    for i in (0,1):
        z=d[a+str(i)][key]['epochs'][-1]
        p(f"|{label} {['기존','제어'][i]}|{fseq(z['values'])}|{z['mean']:.4f}|{z['median']:.4f}|")
p("""
잡음 제어의 평균 개선은 모든 시드에 고르게 나타나지 않았다. 시드 10에서 큰 폭으로 개선됐지만 9와 11에서는 악화됐다. 시드 9의 불안정을 해소했다고 볼 수 없다.

## 3. A₁ → B → A₂
새로운 잡음 모델에서 배치 1, 64토큰마다 한 번 갱신한다. 구간당 160청크, 한 경로당 30,720토큰과 480청크다. 30,720회의 가중치 갱신으로 세지 않는다. TinyShakespeare 첫 부분, PTB, TinyShakespeare의 이전에 쓰지 않은 다음 구간이다. 상태를 초기화하지 않는다. 첫 A 뒤 OFF는 가중치와 측면 연결을 모두 동결한다. 검증은 고정 별도 배열이며 재학습하지 않는다. BPC는 각 청크의 PC 갱신 전 손실이다. 잡음 크기 산정에 청크 통계가 들어가므로 엄격한 토큰별 실시간 인과 실험으로 해석할 수 없다.

|제어|학습|A₁|B|A₂|A 망각|B 망각|B 이득|A₂ 이득|
|---|---|---|---|---|---|---|---|---|""")
for c in (0,1):
    for on in (0,1):
        z=d[f'stream{c}{on}']
        p(f"|{['기존','제어'][c]}|{['OFF','ON'][on]}|"+fseq([z[k]['mean'] for k in ['pre0','pre1','pre2','forgetA','forgetB']])+'|'+(fseq([z['gain1']['mean'],z['gain2']['mean']]) if on else '—|—')+'|')
p("""
망각은 다음 구간을 거친 뒤 직전 도메인의 검증 BPC 증가분이다. 양수면 악화다. 학습 이득은 해당 구간의 OFF−ON이며 양수면 개선이다. 각 시드와 원시 구간은 JSON에 포함했다.

## 4. 재현과 감사 범위
* GPU 한 장, 5시드 7~11. [계획과 심판](experiments/round10b/locked.sha256)을 이식 전 고정했다. 원본 R9와 R10 기준 파일을 실행 전후 대조했다. 모든 학습은 forbid_autograd 아래서 실행하고 파라미터 grad 부재를 검사했다. 원래 클래스는 청크 안에서 중간값 목록과 고정 크기 보조 상태를 쓴다. R9 장부에 모든 임시 할당이 잡히지 않으며 10B에서 새 바이트 단위 전체 메모리 불변성을 입증하지 않았다.
* [GPU 실행](experiments/round10b/engine10b.py)은 손실 스칼라의 CPU 동기화만 미뤄 고정 학습 배치 계산을 캡처한다. 각 PTB 실행의 첫 배치에서 원본과 손실·기울기·측면 상태를 대조했다. 마지막 소배치와 최적화기는 원본 경로다. 전 학습 궤적의 비트 동일성은 보장하지 않는다.
* R10의 [적대적 감사](experiments/adversarial10/AUDIT_KO.md)에서는 1,920/1,920을 재현했다. 형식을 이용한 무학습 규칙도 만점이었다. 잡음에 같은 키와 0을 128회 넣으면 106/1,920으로 내려갔다. R10과 10B의 수치는 합산하지 않는다. [회로 비용 근거](ENERGY_R10.md)는 R10 전용이며 10B 신경망의 비용으로 전용할 수 없다.
* 새 체크아웃에서 python -B verify_round10b.py로 공개 해시를 확인한다. 재실행하려면 python -B verify_round10b.py --data --prepare 후 experiments/replay10b에서 python -B judge10b.py recall, ptb, stream을 각 모드별 한 번씩 호출한다. 원 실험의 외부 ADC 엑셀과 초록 캐시를 배포하지 않으므로 새 재실행 폴더의 검사 목록에서 그 둘만 제외한다. 원래 잠금 심판과 공개 실험 폴더는 유지한다. 전체 결과 재집계는 experiments/round10b에서 python -B summarize10b.py를 쓴다.
""")
(root/'ROUND10B_REPORT_KO.md').write_text('\n'.join(lines),encoding='utf8')
