from pathlib import Path
import json,hashlib,math
from replay import verify,sha
def read(f):return json.loads(Path(f).read_text())
manifest=verify()
assert manifest==read('before.json')
seeds=range(7,12)
prior=read('../../results/results_round10_three_walls.json')
R=[read(f'rep{i}.json') for i in seeds]
A=[read(f'attack{i}.json') for i in seeds]
B=[read(f'blind{i}.json') for i in seeds]
C=read('baseline.json')
assert all('DONE' in Path(k+'.log').read_text() for k in ['replay','attack','blind'])
for line in Path('replay.sha256').read_text().splitlines()+Path('attack.sha256').read_text().splitlines():
    h,f=line.split(maxsplit=1)
    assert sha(f)==h.lower()
match=[r['replay']==v for r,v in zip(R,prior['recall'])]
n=sum(sum(r['match']) for r in R)
assert all(r['unchanged_and_label_free'] for r in R)
counts={k:{w:{a:sum(row[k][w][a] for row in A) for a in ['correct','zero','rotate','negate']} for w in ('32','64')} for k in A[0]}
blind={k:{arm:{f:sum(row[k][arm][f] for row in B) for f in B[0][k][arm]} for arm in ('learned','block')} for k in B[0]}
bases={k:sum(r[k] for r in C) for k in ['raw_rule','original','new']}
assert all(v['learned']['n']==1920 for v in blind.values())
def ratio(c):return f'{c}/1920 ({c/19.2:.2f}%)'
def hit(k,w='64',field='correct'):return ratio(counts[k][w][field])
out=[]
p=out.append
p(f"""# Round 10의 100% 적대적 감사
## 판정
공개 형식의 제한된 연상 기억 점수는 재현됐다. 무학습 대조군도 만점이다. 일반 장기 기억력 향상, 학습의 필수성, R9보다 우수한 범용 신용 할당을 이 결과만으로 주장할 수 없다.

## 1. 원실험의 재현과 누출 검사
* 원본 해시 목록 {len(manifest)}항목을 전후 대조했다. 새 폴더에서 같은 5시드, 5개 조건, 900회씩 다시 학습했다. 무작위 수 소비 순서를 보존했다. 원본과 엄격판의 정오 비트열 {n}/50개 일치, JSON 재직렬화 후 전체 시드 레코드 {sum(match)}/5개 일치. 재실행 로그의 exact_json은 파이썬 tuple과 JSON list를 직접 대조한 값이다. 파일 간 비교는 양쪽을 같은 JSON 자료형으로 읽었다.
* 잠금 심판의 query에서 평가는 y를 읽지 않는다. 평가 때 y=None으로 호출한 로짓을 실제 y를 넣은 로짓과 전부 대조했다. 각 배치 전후 K, V, z, W, fb가 평가 시작 시점과 동일했다. M과 E는 각 배치에서 초기화한다. 추론에 정답이 직접 들어가거나 평가 중 가중치가 갱신된 증거는 없다.
* 학습 때는 6/22/70개 잡음, 평가 때는 270개 잡음이다. 길이가 달라 전체 입력의 완전 중복은 불가능하지만 역할, 키·값 어휘와 라벨 순서는 그대로다. R9와 평가 사례는 같고 입력 처리와 가설 공간은 다르다.
* 기존 엄격판은 심판이 정답 키를 알고 잡음에서 그 키를 없앤다. 마지막 일치 값만 고르면 1920/1920이다. 이 판을 추가 독립 성공 사례로 합산할 수 없다.

## 2. 만점에 학습이 필요한가
* 원시 토큰을 순차 처리해 태그별 64칸 두 표에 마지막 값을 기록하고 끝에 덜 나온 태그의 표에서 읽었다. 외부 저장소·학습·미래 질의 없이 {ratio(bases['raw_rule'])}. 저장 8개와 잡음 270개라는 불균형이 태그 의미를 드러낸다.
* 같은 고정 QR 키·값 부호, M에 같은 크기의 물리 잡음, 초기 학습 입력 한 배치의 태그 개수만으로 저장 기호를 정했다. 정답은 보지 않았다. 저장은 1, 잡음은 0에 가깝게 쓰고 Vᵀ로 값을 복원하면 원본 {ratio(bases['original'])}, 새 입력 {ratio(bases['new'])}. 갱신이 없어 피드백 비대칭은 작용하지 않는다. 정답과 값 번호가 같다는 사전지식을 활용한 구성적 대조군이다.
* 기존 게이트 고정 대조군은 두 기호를 모두 0.5로 쓴다. 이 대조와 차이가 크다는 사실은 기호를 구별할 필요성을 보여준다. 신경망 학습만으로 만점이 가능하다는 뜻은 아니다. 폭 64에서는 직교한 키가 64개의 독립 주소를 이룬다. 실제 보관할 유효 키는 평소 7개다.

## 3. 독립 구현에서의 개입
새 난수 880000+시드, 384건씩 총 1920건, 같은 R9 생성기. 고밀도만 980000+시드. 캡처한 파라미터를 고정했다. attack.py는 원본 솔버의 전방 함수를 호출하지 않고, 정답과 적격 흔적을 입력받지 않고, M과 읽기만 독립 계산한다. 테스트 간 동일 난수를 재사용했다. 조건별 분모가 같고 같은 표본에 대한 개입이므로 서로 더하지 않는다.

|개입|폭 32|폭 64|
|---|---|---|""")
for k,label in [('fresh','새 입력'),('change_value','최종 저장 값만 교체, 새 값으로 채점'),('change_query','서로 다른 값의 다른 유효 키 질의'),('remap','64종 열쇠 번호 일괄 치환'),('remove_writes','질의 키의 유효 쓰기를 다른 주소로 이동, 기존 답 기준'),('swap_tags','태그 기호 반전, 기존 의미 기준'),('all_store','모든 태그를 저장으로 통일'),('dense63','유효 키 63개, 저장 64개'),('random_collisions','270개 잡음 키를 질의 키로, 값은 무작위'),('attack_32','마지막 잡음 32개에 동일 오답'),('attack_64','64개'),('attack_128','128개'),('attack_270','270개')]:
    p(f"|{label}|{hit(k,'32')}|{hit(k)}|")
for k,label in [('zero','저장 행렬 0'),('rotate','사례 간 기억 한 칸 회전'),('negate','기억 부호 반전')]:
    p(f"|{label}|{hit('fresh','32',k)}|{hit('fresh','64',k)}|")
p("""
저장값과 질문을 바꾸면 답이 바뀐다. 기억을 지우거나 다른 사례와 바꾸면 성능이 급락한다. 회전·삭제는 직접 누출 점검용으로 쓰고 원래 과제 성적으로 간주하지 않는다. 태그 반전은 학습한 부호의 의미를 뒤집는 분포 변화다. 오답 반복은 정답을 아는 공격이며 다음 실험은 그 의존성을 제거했다.

## 4. 잡음 누적 경로의 사후 진단
마지막 k개 사건은 모두 잡음인 것을 확인했다. 평가자가 질의 키만 알고 그 주소에 값 0을 반복했다. 입력 길이, 태그와 유효 저장을 보존했다. 우연히 실제 답이 0인 사례를 별도 분리했다. 같은 난수와 같은 읽기 가중치로 잡음 게이트만 거의 0으로 만든 실험을 짝지었다. 이 개입은 원인 진단용이며 새 모델 성적으로 세지 않는다.

|반복|학습 게이트|실제 답이 0이 아닌데 0 출력|잡음 쓰기 차단|
|---|---|---|---|""")
for k,v in blind.items():
    a=v['learned']
    p(f"|{k}|{ratio(a['correct'])}|{a['to_zero']}/{a['nonzero']}|{ratio(v['block']['correct'])}|")
g=[r['replay']['results'][2]['gate'][1] for r in R]
half=[math.log(.5)/math.log1p(-b) for b in g]
p(f"""
폭 64에서 잡음 쓰기 계수는 {min(g):.6f}~{max(g):.6f}다. 직교 키 하나에 같은 오답을 계속 쓰면 다른 비이상성을 생략한 기존 값의 계수는 (1−b)ᵏ이고 반감기는 {min(half):.1f}~{max(half):.1f}회다. 실제로는 상태 감쇠·잡음·읽기 가중치도 영향을 준다. 무작위 잡음과 일관된 오답 간 차이가 크다. 이는 공격 조건의 취약점이며 원본 점수를 소급 변경하지 않는다.

## 5. 한계와 후속 검증
* 원 심판 O(1) 검사는 동일한 한 사건을 반복하며 CUDA 할당만 잰다. 실제 평가 함수는 사건 전체를 GPU로 미리 보낸다. 배치 32에서 int64 사건 입력만 32×834×8=213504 B다. 선수의 지속 상태가 고정이라는 주장과 전체 실행의 메모리 불변은 다르다.
* 정확도 감사는 사후 실험이다. 원본 코드의 생성기와 캡처 파라미터를 공유한다. 공격 조건들은 원본 분포 확률 추정이 아니다. 새 독립 테스트에서 태그 빈도를 균형화하고 역할을 문맥에 따라 바꾸며, 입력 파서와 정답 부호에 같은 접근을 준 고정 표·학습 모델을 함께 채점할 필요가 있다.
* 재현 순서 replay.py → attack.py → baseline.py → blind.py → summarize.py. 원본 해시 검증에 상위 레포가 필요하다. 전체 JSON과 사례별 예측, 모델 스냅숏, 로그를 이 폴더에 남겼다.""")
Path('AUDIT_KO.md').write_text('\n'.join(out)+'\n',encoding='utf8')
Path('audit.json').write_text(json.dumps(dict(replay_json_match=match,bitmap_match=n,baseline=bases,cases=counts,blind=blind,noise_gate=g,half=half),indent=2))
Path('after.json').write_text(json.dumps(manifest))
Path('audit.sha256').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(Path('.').iterdir()) if f.is_file() and f.name!='audit.sha256'))
print(n,match,bases,counts['fresh'],blind['128'])
