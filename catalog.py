import json
notes="""S5 대각 상태 참고|일반 학습 역전파|고정 추론
초기점 복귀 채택|로컬 손실로 제한|초기값 필요
SI 기각|경로 중요도에 기울기 필요|파라미터별 추가 상태
TTT 참고|내부 갱신과 외부 훈련 구별|고정 learner 가능
delta 오차 쓰기 채택|외부 encoder 고정|행렬 고정
제한 문맥 채택|신경 생성기 제외|표 크기 제한 필요
다중 반사 기각|여러 단계 학습비|반사별 흔적 증가
Mesa 참고|외부 최적화 제외|역행렬 상태 비용
소거와 쓰기 분리 참고|투영 훈련 미해결|고정 행렬
희소 순방향 미분 원리 채택|희소화 편향 주의|고정 폭 야코비안
음의 고유값 기각|진동·잡음 위험|고정 행렬
온라인 장기 미분 채택|층간 역전파 제외|대각 조건 한계
국소 로그손실 채택|단일 로컬층|고정 라우팅
열별 온라인 학습 참고|부분 경로 제한|폭 비용
쓰기 게이트 채택|일반 본체 제외|고정 행렬
CDS 채택|회로|샘플 용량 추가
잔류 오프셋 참고|회로|다른 변조기
9T 에너지 상단 참고|회로|6T와 구별
28nm ADC 채택|회로|변환기 공유 제한
65nm DAC 채택|회로|고속 부하 비용
전하 영역 CIM 참고|회로|추론 매크로 한계
국소 신용 참고|근사 조절|추가 흔적
RFLO 참고|무작위 피드백 편향|고정 흔적
복합 시냅스 참고|비지도 기억 모델|단계별 용량 비용
가소성 진단 채택|CBP 역전파 제외|유용도 상태 추가
28nm 6T 면적 참고|회로|최소점과 동작점 구별
65nm 6T 최소 에너지 참고|회로|속도 차이
8T R/W 기준 채택|회로|포트 수 차이
28nm DAC 채택|회로|고속 외삽 주의
65nm ADC 참고|회로|속도 정밀도 차이
스펙트럼 억제 기각|전역 분해 비국소|행렬 분해 비용""".splitlines()
d=json.load(open('metadata2.json'))
assert len(d)==len(notes)
with open('LITERATURE_SCOUT_R10.md','a',encoding='utf8') as f:
 for i,q in enumerate(dict.fromkeys(x['q'] for x in map(json.loads,open('scout_api.jsonl',encoding='utf8')))):print(f'{i+1}. {q}',file=f)
 print('\n## 검증 서지와 판단\n논문 및 저자 | 판단 | 신용 경로 | 상태 | 아날로그\n---|---|---|---|---',file=f)
 for (k,(t,y,a,*_)),n in zip(d.items(),notes):
  u=('https://doi.org/' if '/' in k else 'https://arxiv.org/abs/')+k
  print(f'[{t} ({y}, {k})]({u}) · {", ".join(a)} | {n} | '+('셀·학습 결합 미검증' if '회로' in n else '잡음·비대칭·SC 결합 미확인'),file=f)
 print('\n[ADC Performance Survey](https://github.com/bmurmann/ADC-survey) rev20260801, ISSCC 시트, 2022 DACLS 행의 P/fs를 사용한다.',file=f)
