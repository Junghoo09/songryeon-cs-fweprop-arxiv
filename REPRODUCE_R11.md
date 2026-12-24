# Round 11 검증과 재실행

저장된 결과를 검사하려면 저장소 최상위에서 다음을 실행한다. 체크섬은 배포본 일치 검사이며 사전등록 시점의 독립 인증은 아니다.

```sh
sha256sum -c round11_locked.sha256
sha256sum -c extension11.sha256
sha256sum -c static11.sha256
sha256sum -c round11_release.sha256
python -B summarize11.py
git diff --exit-code -- results/results_round11.json
```

집계에는 torch와 transformers가 필요하다. 재학습은 결과가 남아 있으면 건너뛴다. 새 복제본 별도 디렉터리에서 기존 results/r11을 다른 곳으로 옮기고 진행한다. Python 3.12, torch 2.9.0+cu128, transformers 5.17.0, accelerate 1.15.0, bitsandbytes 0.50.2, numpy 2.5.3, 3090 24GB 3장이다. 공용 서버에서는 각 장치의 사용 허가와 가용 상태를 먼저 확인한다.

* 원 논문의 data_arxiv 배열은 Round 9 결과의 data_sha256과 일치해야 한다. [Gutenberg 11](https://www.gutenberg.org/cache/epub/11/pg11.txt)은 .git/alice에 둔다. 파일 버전과 줄바꿈에 주의한다. 확장 심판의 SHA256과 맞지 않으면 중단한다.
* 로컬 허깅페이스 캐시에 Qwen/Qwen3-0.6B (c1899de289a04d12100db370d81485cdf75e47ca), Qwen/Qwen3-14B (40c069824f4251a91eefaf281ebe4c544efd3e18), Qwen/Qwen3-32B-AWQ (0499c3ac83fdef8810b907a23894ba91e95eddd8) 스냅샷을 각 1개씩 준비한다. AWQ 연산은 vLLM 0.12.0의 호환 휠에서 vllm/_C.abi3.so를 추출해 .git/ops/vllm/에 둔다. 외부 가중치와 실행 라이브러리는 미포함이다.
* CUDA_DEVICE_ORDER=PCI_BUS_ID와 OMP_NUM_THREADS=2를 설정하고 CUDA_VISIBLE_DEVICES를 한 장씩 배정한 각 셸에서 python -B round11_locked.py 실행 뒤 python -B extension11_locked.py를 실행한다. 기본·확장 작업은 파일 잠금으로 분배된다. 원 실행에서는 먼저 기본 실험을 마친 카드부터 확장 실험에 들어갔다.
* 중단 없는 확장 라우팅 1회에 .git/meter-작업번호.tsv 3,000행이 생긴다. 행 순서는 시드 7~11, 각 시드에서 항상 정밀과 학습 각 300회다. 각 행은 학습군 여부, 선택, 질문 파싱, 대형 답변, 소형 답변, 도구 호출이다. 기억 질문에 앞선 375회 쓰기 파싱은 각 군에 별도로 합산한다. 해당 파일을 results/r11/calls.tsv로 복사한다.
* 추가 대조 gate_audit11.py와 collision11.py는 각각 한 장에서 실행한다. static11.py는 두 셸에서 각각 별도 GPU로 실행해 3시드와 2시드를 분담한다. static_calls 파일의 열은 선택, 질문 파싱, 대형 답변이며 시작 시드가 파일명에 붙는다. 원 실행에서는 기본 라우팅은 GPU 0, 추가 고정 분배는 GPU 2와 1에서 실행했다. 성능과 전력은 실행 환경에 따라 달라진다.
* summarize11.py로 집계한다. GPU 2 단독 환경에서 arena_server.py를 실행한다. 서버는 127.0.0.1에만 바인딩한다. [사용 안내](ARENA_GUIDE_KO.md)를 참고한다.

