import json,statistics as st
from pathlib import Path
d=json.loads(Path('results/results_round10_three_walls.json').read_text())
R=d['r10_recall']
def pct(x):return f"{100*x:.2f}%"
def vals(row):return ' | '.join(f"{x:.4f}" for x in row)
def accuracy(r):return f"{r['correct']}/1920 ({pct(r['mean'])})"
def count(x):return f"{x[0]}/{x[1]}"
def gain(reg,i):return d[f'stream_{reg}_True'][f'gain{i}']['mean']
def stream(reg,on):return d[f'stream_{reg}_{on}']
def last(reg):return d[f'ptb_{reg}']['epochs'][-1]['mean']
def m(r):return f"{r['mean']:.4f}"
lines=[]
p=lines.append
p(f"""# 송련 Round 10 연구 보고서
## 무엇이 달라졌나
* **구조가 주어진 연상 기억**에서 폭 64, 잡음 ON이 {accuracy(R[2]['original'])}를 기록했다. 같은 입력 구조에서 게이트 학습을 멈추면 {accuracy(R[3]['original'])}다. 원래 모델의 인코더를 그대로 고친 결과로 해석할 수 없다.
* **PTB** 5에폭 평균은 기본 {last(0):.4f}, 정규화 {last(.004):.4f} BPC였다. 낮을수록 좋다. Round 9의 3에폭 평균은 로컬 1.9384, BPTT 1.8612다. 스트림에서 첫 전환 후 기본 학습 ON의 선예측 이득은 {gain(0,1):.4f} BPC, 그때 이전 도메인 검증 손실 변화는 {m(stream(0,True)['forget_A'])} BPC다.
* **회로**에서는 오프셋 억제와 비용 증가가 함께 나타났다. 셀마다 ADC와 DAC를 한 번씩 쓰면 기준 조건에서 디지털의 약 13배 에너지가 든다. 변환을 실제로 줄이는 회로가 필요하다.
* 이 세 결과는 서로 다른 하위 실험이다. 24시간 통합 학습, BPTT 대체, 실칩 전성비를 입증하지 않았다.

## 1. L=836, 무힌트 기억
시드마다 32개 × 900회 학습, 12배치 × 32개 평가. Round 9 생성기 및 난수 순서와 동일한 8개 저장과 270개 잡음, 최종 질문 하나다. 각 삼중항의 위치와 필드별 어휘 범위를 심판이 분리한다. 두 태그의 정답 의미는 주지 않는다. 값은 고정 난수 직교 벡터이고 16종 분류기는 0에서 학습한다. 태그별 게이트는 모두 0.5에서 출발한다. 최종 질문 때만 정답을 쓴다.

|조건|원본 맞힘|잡음 재등장 제거|원본 덮어쓰기|원본 거리>640|원본 시드 표준편차|
|---|---|---|---|---|---|""")
for label,x in zip(['16','32','64','64 게이트 고정','64 이상적'],R):
    a=x['original']
    p(f"|{label}|{accuracy(a)}|{accuracy(x['strict'])}|{count(a['overwrite'])}|{count(a['far'])}|{pct(a['sd'])}|")
p("""
|원본 정확도 비율|7|8|9|10|11|평균|
|---|---|---|---|---|---|---|""")
for k in ['Key_Recent16','SongRyeon_Mk','Full_BPTT_Oracle']:
    x=d['r9_recall'][k]
    p(f"|R9 {k}|{vals(x['values'])}|{m(x)}|")
for k,r in zip(['16','32','64','64 고정','64 이상적'],R):
    x=r['original']
    p(f"|R10 {k}|{vals(x['values'])}|{m(x)}|")
p(f"""
R9 Mk와 같은 1,024개 빠른 가중치에서 평균 차이는 {100*R[2]['vs_r9']['mean']:+.2f}%p다. 시드 단위 대응 차이의 양측 부호 반전 전수검사 p={R[2]['vs_r9']['two_sided_signflip']:.4f}. 5쌍은 가능한 부호 조합이 32개라 최소 양측 p=0.0625다. 1,920건을 독립 모델 반복으로 세지 않았다. 검정은 사후 탐색이며 여러 폭을 비교했다. R9 숫자는 저장된 반올림 집계다.

**힌트와 지름길 감사** · 입력만 별도 재생한 input_audit10.json에서 중간 질문 0/1,920, 잡음에 동일 키가 등장한 경우 1,896/1,920, 최종 유효 저장 뒤 동일 키 잡음은 1,838/1,920, 키와 값까지 같은 잡음은 352/1,920이었다. 쓰기 태그를 무시하고 마지막 일치 값을 쓰면 원본 191/1,920, 동일 키 잡음을 무작위 다른 키로 치환한 엄격판 1,920/1,920이다. 엄격판에서 최종 저장 뒤 목표 키 재등장은 **0/1,920**이다. 원본에서 첫 저장만 믿으면 1,614/1,920이다. 306개 덮어쓰기가 차이를 만든다. 두 판은 동일 사례에 대한 개입이므로 합산하지 않았다.

**해석** · M ← M + b(v−Mk)kᵀ, b=σ(zᵢ). Eⱼ ← Eⱼ − b(Eⱼk)kᵀ + 1[i=j] b(1−b)(v−Mk)kᵀ. 전방 민감도 두 장으로 과거 쓰기와 소거를 모두 추적한다. R9의 학습 가능한 키와 t1을 고정 감각 부호로 대체해 신용 할당 범위를 좁혔다. 폭 64에서 직교 키는 서로 투영하지 않으므로 저장 위치를 분리할 수 있다. 7개 유효 키, 16종 값의 한 회상 과제다. 임의 문장 파싱이나 상위 인코더의 일반 신용 할당은 남는다. 엄격판 단독으로는 선택적 쓰기를 입증하기 어렵다. 실제로 고정 게이트도 엄격판에서는 1,918/1,920이다. 원본에서는 194/1,920으로 떨어졌다. 폭 32도 포화되어 이 실험에서 폭 64의 추가 이점은 관찰되지 않았다. 게이트 고정은 잡음 태그까지 모두 절반씩 쓰는 대조이므로, 전방 미분만이 유일한 해결책이라는 결론도 내릴 수 없다.

## 2. PTB와 도메인 전환
R9와 같은 PTB train 1,115,394바이트, validation/test 각 120,000바이트 원본 배열 해시를 대조했다. 길이 64로 잘라 학습 17,428개 문맥, 테스트 119,936개 예측/시드/에폭이다. 매 에폭 시드별 같은 순열을 쓰고 마지막 불완전 배치도 포함한다. 이 실험의 1,900,544개 로짓 가중치는 현재 바이트와 최대 네 개 과거 바이트를 쓰는 5개 표의 합이다. 각 행별 동시 사용 횟수의 제곱근으로 나눈 SGD를 쓰며 학습률은 .45다. 활성 행에만 초기점 0을 향해 L2를 적용한 군과 대조한다. 3에폭 R9는 별도 검증 LR 탐색을 했고 R10은 고정이다. 여기서의 안정성은 짧은 문맥 모델에 한정된다.

|테스트 BPC|시드|1|2|3|4|5|
|---|---|---|---|---|---|---|""")
for label,ep in [('R9 로컬',d['r9_ptb']['ptb_3ep__local']),('R9 BPTT',d['r9_ptb']['ptb_3ep__bptt_matched_clip'])]:
    p(f"|{label}|평균|{vals([x['mean'] for x in ep])}|—|—|")
for reg in [0,.004]:
    for x in d['ptb']:
        if x['reg']==reg:p(f"|λ={reg}|{x['seed']}|{vals([v['test'] for v in x['epochs']])}|")
    p(f"|λ={reg}|평균|{vals([x['mean'] for x in d[f'ptb_{reg}']['epochs']])}|")
p("""
잠금 스파이크 기준은 매 에폭 후반 배치 손실이 전반 272배치 중앙값보다 0.5 BPC 초과한 횟수다. R9는 배치 원시값이 없어 같은 기준으로 비교할 수 없다. 별도 사후 지표로 에폭 테스트가 직전보다 0.25 BPC 초과 악화한 경우를 세었다. R9 로컬은 10회 전환 중 1회로, seed 9에서 1.8961 → 2.4271이다.""")
for reg in [0,.004]:
    x=d[f'ptb_{reg}']
    p(f"\n* λ={reg} 후반 배치 {x['late_spikes']}/{x['n_late']}, 에폭 급등 {sum(x['worse_by_gt_0_25'])}/20, 비유한 발산 0/5.")
p("""
### 리플레이 없는 30,000회 선예측
각 시드·조건은 새 상태에서 시작한다. A₁ TinyShakespeare, B PTB, A₂ TinyShakespeare의 이전에 읽지 않은 다음 구간을 순서대로 각 10,000회 읽는다. 첫 A에서는 모두 학습하며 OFF는 그 뒤 가중치를 고정한다. 입력 이력은 계속 이동한다. 검증셋 읽기는 학습에 쓰지 않는다. 이득은 OFF−ON, 망각은 전환 후 이전 도메인 검증 BPC에서 전환 전 값을 뺀 수치다. 양수면 손실이 늘었다.

|λ|가소성|A₁|B|A₂|A 망각|B 망각|B 이득|A₂ 이득|
|---|---|---|---|---|---|---|---|---|""")
for reg in [0,.004]:
    for on in [False,True]:
        s=stream(reg,on)
        p(f"|{reg}|{on}|"+vals([s[k]['mean'] for k in ['pre0','pre1','pre2','forget_A','forget_B']])+('|'+vals([gain(reg,i) for i in [1,2]]) if on else '|—|—')+'|')
p("""
정규화군은 5에폭 PTB가 기본보다 0.0828 BPC 높고, 첫 전환에서 이전 도메인 손실 증가도 0.2416으로 기본 0.2282보다 컸다. 이 설정에서 정규화 가설은 지지되지 않았다. 시드 9 급등이 반복되지 않았어도 기본 모델의 5에폭 평균은 Round 9 로컬 3에폭보다 0.1098 BPC 높아 성능 향상 목표에는 미달했다.\n\n개별 1,000회 구간과 시드별 망각은 JSON의 stream에 있다. 고정군에서도 검증 잡음 때문에 0 근처 미세 변화가 생긴다. 두 전환만으로 장기간 가소성 보존을 판단할 수 없다.

## 3. 오프셋과 변환 비용
ngspice 38, 50 ns, 5,000주기. 100 fF 홀드, 1 pA 누설, 같은 주기에 추가 100 fF에 샘플한 오프셋을 98% 이득으로 뺐다. 98%는 설계 가정이며 실제 실리콘에서 확인한 이득이 아니다. 신호가 없는 DC 누적을 본다.

|a|입력 μV/스텝|기본 mV|CDS mV|억제 배율|기본 ±500 mV 초과|
|---|---|---|---|---|---|""")
for x in d['spice']:
    p(f"|{x['a']}|{x['pedestal_uV']}|{1000*x['plain']:.3f}|{1000*x['corrected']:.3f}|{x['suppression']:.2f}|{x['plain_overrail']}|")
x=d['spice'][0]
p(f"""
시계 부하만 {x['clock_W']*1e6:.3f} → {(x['clock_W']+x['extra_clock_W'])*1e6:.3f} μW, 용량은 100 → 200 fF다. 범위를 벗어난 값은 포화 전 수학적 외삽이다. 1/(1−a) 누적은 잔류 오차에도 그대로 작용한다. 가장 긴 a에서 5,000회 값은 정상상태에 미달한다.

### 에너지와 면적
[근거·수식·경계](ENERGY_R10.md). 한 사건당 3,072셀을 갱신하는 조건이다. g는 한 ADC·DAC 변환쌍이 담당하는 셀 수다. 3종 변환기 × 3종 SRAM × 보존율 4종 × 오프셋 2종 × g 5종의 360개 가정 중 {sum(x['digital_over_mixed']>1 for x in d['system'])}개에서만 혼합신호가 낮았다. 이 비율은 성공 확률이 아니다. 비용이 비싼 SRAM은 디지털에도 불리하다.

|변환기·SRAM|a|μV|g|디지털 pJ|혼합 pJ|디지털/혼합|디지털 mm²|혼합 mm²|손익분기 g 초과|
|---|---|---|---|---|---|---|---|---|---|""")
for x in d['system']:
    if x['adc_dac']!=x['sram']:continue
    if not ((x['a']==.995 and x['ped_uV']==100 and x['sharing'] in [1,16,64]) or (x['adc_dac']=='base' and x['sharing']==16 and (x['a']!=.995 or x['ped_uV']!=100))):continue
    p(f"|{x['adc_dac']}|{x['a']}|{x['ped_uV']}|{x['sharing']}|{x['digital_pJ']:.1f}|{x['mixed_pJ']:.1f}|{x['digital_over_mixed']:.3f}|{x['digital_mm2']:.3f}|{x['mixed_mm2']:.3f}|{x['required_sharing_gt']:.2f}|")
p("""
기준 a=.995, g=16에서 100 μV일 때의 작은 이득은 500 μV에서 사라진다. 면적도 기준 조건에서 커졌다. 공유 회로가 동일 연산을 수행하는지, DAC와 ADC가 설정 회로와 같은 유효 정밀도를 내는지는 미확인이다.

## 4. 검증 경계
* 심판 SHA-256 **"""+d['referee']+"""**. 선수 SHA-256 **"""+d['player']+"""**. 1차 기준 해시 6개 대조. FP64 중앙 차분 간격 10⁻⁵, 한계 2×10⁻⁸. 최대 절댓값 오차 """+f"{max(d['gate0'].values()):.3g}"+""". 이상 조건의 게이트, 출력, 두 국소 손실을 검사했다. 비대칭 피드백과 잡음이 적용된 갱신은 정확한 미분이 아니다. 첫 실행은 bool 차감 자료형 오류로 Gate 0에서 중단되었다. 선수의 형변환만 고쳤으며 첫 로그 main10.log도 남겼다.
* 모든 GPU 학습은 forbid_autograd, inference_mode, 등록 텐서 grad 없음 검사를 거쳤다. 심판이 상태 저장소 주소·형상·자료형·크기를 검사하며 선수에는 모듈 전역 학습 상태나 모델 객체가 없다. 입력 배열과 통계는 심판이 갖는다. 감사에서 L은 batch=1 반복 호출 수다. 기억은 호출당 한 사건과 한 읽기, 언어는 한 바이트를 썼다. CUDA peak allocated 증가량에 CPU, 캐시 예약분, 심판의 전체 입력은 포함되지 않는다. 정적 제한 및 동적 검사로 임의의 악성 코드가 숨긴 모든 메모리를 수학적으로 배제할 수는 없다.

|조건 (폭, 흔적, 비이상)|등록 스칼라|등록 B|피크 증가 B (64/256/836/2048)|
|---|---|---|---|""")
for k,x in d['audit'].items():
    a=x['rows']
    p(f"|{k}|{a[0][1]}|{a[0][2]}|"+'/'.join(str(r[3]) for r in a)+'|')
p(f"""
폭 0 행은 언어 모델이다. R9 Mk 스트림 상태 39,386개에는 공유 가중치가 빠진다. 폭 64 R10은 사건 상태 3,072개, 고정 부호·피드백·학습 가중치까지 7,938개다. 상태 회계와 모델의 가정이 달라 동일한 전체 하드웨어 비용을 뜻하지 않는다.

기억은 매 사건마다 상태와 흔적에 a=.9999³, 잔류 0.00002×3, RMS 2%×√3 잡음을 적용했다. 삼중항 내 세 번의 독립 잡음을 뭉친 근사다. 언어는 활성 로짓 읽기에만 RMS 2% 및 0.00002를 더한다. 전체 SRAM의 누적 열화는 없다. 피드백의 고정 가우스 승산 오차 표준편차는 10%다. GPU와 SPICE의 결합 시뮬레이션은 수행하지 않았다.

## 재현
Peter-PC, {d['gpu']}, torch {d['torch']}, 주 심판 {d['seconds']:.1f}초. 신규 브랜치 exp/round10-three-walls에서 python -B prepare_datasets.py로 공개 배열을 준비하고 bibliography.py 끝의 테스트 배열 준비부를 사용한다. python -B -u round10_three_walls_locked.py, python -B run_spice10.py, python -B input_audit10.py, python -B aggregate10.py, python -B report10.py 순서다. ngspice 38 콘솔 실행 파일 위치는 run_spice10.py 참조. GPU 산술의 비트 동일성을 강제하지 않았다. 원시 성적은 progress10.json, 독립 회로 로그는 spice10/, 합본은 results/results_round10_three_walls.json이다. 후속 입력 감사·집계·회로 계산은 주 심판 해시 범위 밖이며 개별 해시를 보존했다.""")
Path('ROUND10_REPORT_KO.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
