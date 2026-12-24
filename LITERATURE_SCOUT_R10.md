# SongRyeon Round 10 · Probing & Pushing the Three Walls
## 탐색과 반증 순서
기준 6a53e8f, Peter-PC 단일 GPU. 신규 심판과 선수 작성 전 확정한 계획이다. 2020–2026년 범위의 Python arXiv HTTP/HTTPS, OpenAlex 검색 28개 질의, 84회 HTTP 200. 동일 arXiv 결과 중복과 무응답 논문 수를 구별한다. 질의당 상위 8편 한도이며 웹 검색과 원 논문 페이지, 별도 ID 조회로 보완했다. 모든 출판물을 망라하거나 불가능성을 증명한 결과로 해석할 수 없다. scout_api.jsonl은 검색 후보, metadata2.json은 채택·기각 근거가 된 식별자별 서지다. Crossref 429 및 무관 매칭은 쓰지 않았다. 표 제목은 버전 변경을 고려하여 ID 재조회본을 쓴다.

1. 웹에서 Gated DeltaNet, DeltaProduct, TTT, SnAp, Dohare, SI, Benna, chopper와 CIM을 교차 검색했다. 첫 API 묶음은 아래 1–7번이다. 순환 추론이 고정 공간이어도 전체 훈련이 로컬인지 별개다. 단순 소거 게이트는 오래된 신호와 잡음을 함께 지운다. 가소성 유지와 기억 보존 역시 별개의 결과다.
2. 8–14번과 웹의 Online LRU, RFLO, MDGL, S5, Mesa, Householder 및 CDS로 재검색했다. 장거리 신용 할당에 순방향 민감도를 쓰면 이력은 사라져도 큰 야코비안이 남는다. 일반적인 리플레이 제거 기법은 역전파를 유지할 수 있다. 오프셋 제거는 샘플 잡음과 DAC 비용을 보장하지 않는다.
3. 15–22번에서 작은 학습 부분공간, 로컬 예측, 재생 정규화, 잔류 오프셋을 조사했다. 온라인 LRU의 대각 구조가 일반 delta 행렬과 같지 않고, 최소 에너지 수치로는 실제 클록의 읽기와 쓰기 비용이 분리되지 않는다. Egg 명칭은 관련 방법의 정확한 식별에 실패하여 인용하지 않는다.
4. 23–28번과 웹의 6T 매크로, 논문별 읽기·쓰기, Murmann ADC survey, DAC 실측, SingularClip을 확인했다. 6T 비트 최소 에너지와 8T 사이클 측정값은 따로 다룬다. 같은 공정·속도·정밀도·부하로 통합 실측한 근거를 찾지 못했다.

## 미해결 교집합과 사전 가설
조사 범위에서 세 조건을 동시에 실증한 단일 논문을 확인하지 못했다. 각 항목은 원 논문의 결함 판정이 아닌 여기서의 이식 위험이다. 아날로그 열은 2% RMS 잡음, 10% 피드백 비대칭, SC 누설·페데스털의 동시 보장을 뜻한다.

* H1. Round 9의 731–795행은 마지막 쓰기와 ring에는 소거항이 있으나 과거 M_k의 근사에 동일 항이 없고 t1 값 경로는 근거리다. 고정 직교 감각 부호와 delta 쓰기, SnAp/온라인 LRU에서 동기화한 소수 파라미터의 전방 미분 원리를 결합한다. 키 자체는 고정하고 두 종류의 입력 기호에 대해 쓰기 세기를 똑같이 초기화한다. 마지막 출력 오차만으로 어느 기호에 쓸지 학습한다. 두 민감도 행렬에도 delta 소거를 적용한다. 고정 난수 값 부호에서 분류 로짓까지의 국소 CE 읽기도 학습한다. 기호의 정답 의미, 질의 키, 중간 정답 제공 금지. 삼중항 경계와 필드 구분은 주어진 구조적 사전지식이다. 일반 t1 복구나 동등한 표현 학습으로 해석하지 않는다. 키 폭 16/32/64, 전방 흔적 제거, 이상 및 비이상 조건을 비교한다. R9와 동일 생성기 및 별도 엄격 무재등장 대조를 쓴다. 가설은 소거를 포함하는 흔적과 낮은 키 상관성이 장거리 간섭을 줄인다는 것이다.
* H2. GLN의 온라인 국소 로그손실, n-gram의 제한 문맥, 초기점 복귀 정규화를 결합한다. 고정 해시로 선택한 가산 로짓에 활성 행별 정규화를 적용해 과거 확신이 늦은 적응을 방해하는지 본다. R9의 재귀 모델 자체에 대한 치료 실험은 아니다. 256바이트 출력, 약 1.9M 가중치, PTB 5에폭에서 정규화 유무를 비교한다. 연속 A→B→A에서는 첫 A 후 학습 중단 대조와 나머지 두 적응군을 비교한다. 전환 전후 고정 검증셋과 실시간 선예측 오차를 분리한다. 미래 입력, 재생, 검증 업데이트 금지.
* H3. Enz–Temes의 상관 표본 차감과 Wu 등의 잔여 오프셋 문제를 적용한다. 같은 주기 오프셋을 먼저 샘플하고 쓰기에서 빼며 이득 불일치와 누설을 남긴다. 50 ns, 100 fF 과도해석과 이산 근사를 비교한다. 주변부 포함 이득은 변환 개수와 유효 보존 시간에 따라 뒤집힐 수 있다. 총량 모델의 미측정 가정과 측정 근거를 분리한다.

## 질의 순서
1. Gated DeltaNet
2. fast weights linear attention
3. loss of plasticity
4. chopper stabilization
5. charge domain CIM
6. test time training
7. synaptic consolidation
8. online recurrent learning
9. local learning rules
10. associative recall delta rule
11. continual learning without replay
12. weight normalization plasticity
13. correlated double sampling integrator
14. 65nm current steering DAC
15. online learning of long-range dependencies
16. Gated Linear Networks
17. plasticity regenerative regularization
18. delta rule linear transformers
19. chopper residual offset
20. charge injection compensation
21. online learning language modeling
22. eligibility propagation
23. 6T SRAM energy per access
24. SAR ADC 65 nm
25. 28 nm digital to analog converter
26. spectral normalization continual learning
27. online n-gram prediction
28. orthogonal associative memory

## 검증 서지와 판단
논문 및 저자 | 판단 | 신용 경로 | 상태 | 아날로그
---|---|---|---|---
[Simplified State Space Layers for Sequence Modeling (2022, 2208.04933)](https://arxiv.org/abs/2208.04933) · Jimmy T. H. Smith, Andrew Warrington, Scott W. Linderman | S5 대각 상태 참고|일반 학습 역전파|고정 추론 | 잡음·비대칭·SC 결합 미확인
[Maintaining Plasticity in Continual Learning via Regenerative Regularization (2023, 2308.11958)](https://arxiv.org/abs/2308.11958) · Saurabh Kumar, Henrik Marklund, Benjamin Van Roy | 초기점 복귀 채택|로컬 손실로 제한|초기값 필요 | 잡음·비대칭·SC 결합 미확인
[Continual Learning Through Synaptic Intelligence (2017, 1703.04200)](https://arxiv.org/abs/1703.04200) · Friedemann Zenke, Ben Poole, Surya Ganguli | SI 기각|경로 중요도에 기울기 필요|파라미터별 추가 상태 | 잡음·비대칭·SC 결합 미확인
[Learning to (Learn at Test Time): RNNs with Expressive Hidden States (2024, 2407.04620)](https://arxiv.org/abs/2407.04620) · Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin | TTT 참고|내부 갱신과 외부 훈련 구별|고정 learner 가능 | 잡음·비대칭·SC 결합 미확인
[Linear Transformers Are Secretly Fast Weight Programmers (2021, 2102.11174)](https://arxiv.org/abs/2102.11174) · Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber | delta 오차 쓰기 채택|외부 encoder 고정|행렬 고정 | 잡음·비대칭·SC 결합 미확인
[$N$-gram Is Back: Residual Learning of Neural Text Generation with $n$-gram Language Model (2022, 2210.14431)](https://arxiv.org/abs/2210.14431) · Huayang Li, Deng Cai, Jin Xu, Taro Watanabe | 제한 문맥 채택|신경 생성기 제외|표 크기 제한 필요 | 잡음·비대칭·SC 결합 미확인
[DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products (2025, 2502.10297)](https://arxiv.org/abs/2502.10297) · Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | 다중 반사 기각|여러 단계 학습비|반사별 흔적 증가 | 잡음·비대칭·SC 결합 미확인
[MesaNet: Sequence Modeling by Locally Optimal Test-Time Training (2025, 2506.05233)](https://arxiv.org/abs/2506.05233) · Johannes von Oswald, Nino Scherrer, Seijin Kobayashi, Luca Versari, Songlin Yang, Sarthak Mittal, Maximilian Schlegel, Kaitlin Maile, Yanick Schimpf, Oliver Sieberling, Alexander Meulemans, Rif A. Saurous, Guillaume Lajoie, Charlotte Frenkel, Razvan Pascanu, Blaise Agüera y Arcas, João Sacramento | Mesa 참고|외부 최적화 제외|역행렬 상태 비용 | 잡음·비대칭·SC 결합 미확인
[Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention (2026, 2605.22791)](https://arxiv.org/abs/2605.22791) · Ali Hatamizadeh, Yejin Choi, Jan Kautz | 소거와 쓰기 분리 참고|투영 훈련 미해결|고정 행렬 | 잡음·비대칭·SC 결합 미확인
[A Practical Sparse Approximation for Real Time Recurrent Learning (2020, 2006.07232)](https://arxiv.org/abs/2006.07232) · Jacob Menick, Erich Elsen, Utku Evci, Simon Osindero, Karen Simonyan, Alex Graves | 희소 순방향 미분 원리 채택|희소화 편향 주의|고정 폭 야코비안 | 잡음·비대칭·SC 결합 미확인
[Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues (2024, 2411.12537)](https://arxiv.org/abs/2411.12537) · Riccardo Grazzi, Julien Siems, Arber Zela, Jörg K. H. Franke, Frank Hutter, Massimiliano Pontil | 음의 고유값 기각|진동·잡음 위험|고정 행렬 | 잡음·비대칭·SC 결합 미확인
[Online learning of long-range dependencies (2023, 2305.15947)](https://arxiv.org/abs/2305.15947) · Nicolas Zucchet, Robert Meier, Simon Schug, Asier Mujika, João Sacramento | 온라인 장기 미분 채택|층간 역전파 제외|대각 조건 한계 | 잡음·비대칭·SC 결합 미확인
[Gated Linear Networks (2019, 1910.01526)](https://arxiv.org/abs/1910.01526) · Joel Veness, Tor Lattimore, David Budden, Avishkar Bhoopchand, Christopher Mattern, Agnieszka Grabska-Barwinska, Eren Sezener, Jianan Wang, Peter Toth, Simon Schmitt, Marcus Hutter | 국소 로그손실 채택|단일 로컬층|고정 라우팅 | 잡음·비대칭·SC 결합 미확인
[Scalable Online Recurrent Learning Using Columnar Neural Networks (2021, 2103.05787)](https://arxiv.org/abs/2103.05787) · Khurram Javed, Martha White, Rich Sutton | 열별 온라인 학습 참고|부분 경로 제한|폭 비용 | 잡음·비대칭·SC 결합 미확인
[Gated Delta Networks: Improving Mamba2 with Delta Rule (2024, 2412.06464)](https://arxiv.org/abs/2412.06464) · Songlin Yang, Jan Kautz, Ali Hatamizadeh | 쓰기 게이트 채택|일반 본체 제외|고정 행렬 | 잡음·비대칭·SC 결합 미확인
[Circuit techniques for reducing the effects of op-amp imperfections: autozeroing, correlated double sampling, and chopper stabilization (1996, 10.1109/5.542410)](https://doi.org/10.1109/5.542410) · Christian C. Enz, Gábor C. Temes | CDS 채택|회로|샘플 용량 추가 | 셀·학습 결합 미검증
[A sigma-delta modulator with residual offset suppression (2021, 10.1587/elex.18.20210157)](https://doi.org/10.1587/elex.18.20210157) · Jiayu Wu, Kaida Zhang, Hua Chen, Zhiyu Wang, Faxin Yu | 잔류 오프셋 참고|회로|다른 변조기 | 셀·학습 결합 미검증
[A 16kb column-based split cell-VSS, data-aware write-assisted 9T ultra-low voltage SRAM with enhanced read sensing margin in 28nm FDSOI (2017, 10.1109/ASSCC.2017.8240242)](https://doi.org/10.1109/ASSCC.2017.8240242) · M. Sultan M. Siddiqui, Zhao Chuan Lee, Tony Tae-Hyoung Kim | 9T 에너지 상단 참고|회로|6T와 구별 | 셀·학습 결합 미검증
[A 0.82mW 14b 130MS/S Pipelined-SAR ADC With a Distributed Averaging Correlated Level Shifting (DACLS) Ringamp and Bypass-Window Backend (2022, 10.1109/ISSCC42614.2022.9731546)](https://doi.org/10.1109/ISSCC42614.2022.9731546) · Jia‐Ching Wang, Tai-Haur Kuo | 28nm ADC 채택|회로|변환기 공유 제한 | 셀·학습 결합 미검증
[A 12 bit 2.9 GS/s DAC With IM3 $ ≪ -$60 dBc Beyond 1 GHz in 65 nm CMOS (2009, 10.1109/jssc.2009.2032624)](https://doi.org/10.1109/jssc.2009.2032624) · Chi‐Hung Lin, Frank M. L. van der Goes, Jan R. Westra, J Mulder, Yu Lin, Erol Arslan, Emre Ayranci, Xiaodong Liu, Klaas Bult | 65nm DAC 채택|회로|고속 부하 비용 | 셀·학습 결합 미검증
[A Charge-Domain Scalable-Weight In-Memory Computing Macro With Dual-SRAM Architecture for Precision-Scalable DNN Accelerators (2021, 10.1109/tcsi.2021.3080042)](https://doi.org/10.1109/tcsi.2021.3080042) · Eunyoung Lee, Taeyoung Han, Donguk Seo, Gicheol Shin, Jaerok Kim, Seonho Kim, Soyoun Jeong, Johnny Rhe, Jaehyun Park, Jong Hwan Ko, Yoonmyung Lee | 전하 영역 CIM 참고|회로|추론 매크로 한계 | 셀·학습 결합 미검증
[Cell-type–specific neuromodulation guides synaptic credit assignment in a spiking neural network (2021, 10.1073/pnas.2111821118)](https://doi.org/10.1073/pnas.2111821118) · Yuhan Helena Liu, Stephen J Smith, Ştefan Mihalaş, Eric Shea‐Brown, Uygar Sümbül | 국소 신용 참고|근사 조절|추가 흔적 | 잡음·비대칭·SC 결합 미확인
[Local online learning in recurrent networks with random feedback (2019, 10.7554/eLife.43299)](https://doi.org/10.7554/eLife.43299) · James M. Murray | RFLO 참고|무작위 피드백 편향|고정 흔적 | 잡음·비대칭·SC 결합 미확인
[Computational principles of synaptic memory consolidation (2016, 10.1038/nn.4401)](https://doi.org/10.1038/nn.4401) · Marcus K. Benna, Stefano Fusi | 복합 시냅스 참고|비지도 기억 모델|단계별 용량 비용 | 잡음·비대칭·SC 결합 미확인
[Loss of plasticity in deep continual learning (2024, 10.1038/s41586-024-07711-7)](https://doi.org/10.1038/s41586-024-07711-7) · Shibhansh Dohare, J. Fernando Hernandez-Garcia, Qingfeng Lan, Parash Rahman, Ashique Rupam Mahmood, Richard S. Sutton | 가소성 진단 채택|CBP 역전파 제외|유용도 상태 추가 | 잡음·비대칭·SC 결합 미확인
[A 270-mV 6T SRAM Using Row-Based Dual-Phase VDD Control in 28-nm CMOS (2020, 10.1109/tcsi.2020.3019578)](https://doi.org/10.1109/tcsi.2020.3019578) · Chen‐Hsuan Lu, Ying–Tuan Hsu, Bing-Chen Wu, Tsung-Te Liu | 28nm 6T 면적 참고|회로|최소점과 동작점 구별 | 셀·학습 결합 미검증
[A 290-mV, 3.34-MHz, 6T SRAM With pMOS Access Transistors and Boosted Wordline in 65-nm CMOS Technology (2017, 10.1109/jssc.2017.2747151)](https://doi.org/10.1109/jssc.2017.2747151) · Morteza Nabavi, Manoj Sachdev | 65nm 6T 최소 에너지 참고|회로|속도 차이 | 셀·학습 결합 미검증
[A 28-nm 484-fJ/writecycle 650-fJ/readcycle 8T Three-Port FD-SOI SRAM for Image Processor (2016, 10.1587/transele.e99.c.901)](https://doi.org/10.1587/transele.e99.c.901) · Haruki MORI, 洋平 梅木, Shusuke Yoshimoto, Shintaro Izumi, Koji Nii, Hiroshi Kawaguchi, Masahiko Yoshimoto | 8T R/W 기준 채택|회로|포트 수 차이 | 셀·학습 결합 미검증
[A 28nm 8-Bit 32-GS/s DAC Achieving > 55 dBc/> 40 dBc SFDR up to 5.2 GHz/13.6GHz Using 4-Channel NRZ Time-Interleaving with Background Calibration for Direct Digital Signal Synthesis (2025, 10.1109/esserc66193.2025.11213954)](https://doi.org/10.1109/esserc66193.2025.11213954) · Sihao Chen, Chenyu Huang, Huazhong Yang, Xueqing Li | 28nm DAC 채택|회로|고속 외삽 주의 | 셀·학습 결합 미검증
[A 9-bit 100-MS/s 1.46-mW Tri-Level SAR ADC in 65 nm CMOS (2010, 10.1587/transfun.e93.a.2600)](https://doi.org/10.1587/transfun.e93.a.2600) · Yanfei Chen, Sanroku Tsukamoto, Tadahiro Kuroda | 65nm ADC 참고|회로|속도 정밀도 차이 | 셀·학습 결합 미검증
[SingularClip: Preventing Spectral Collapse to Maintain Plasticity in Continual and Reinforcement Learning (2026, 10.48550/arxiv.2608.18319)](https://doi.org/10.48550/arxiv.2608.18319) · Tyler Kastner, Nimrod De La Vega, Amir‐massoud Farahmand | 스펙트럼 억제 기각|전역 분해 비국소|행렬 분해 비용 | 잡음·비대칭·SC 결합 미확인

[ADC Performance Survey](https://github.com/bmurmann/ADC-survey) rev20260801, ISSCC 시트, 2022 DACLS 행의 P/fs를 사용한다.
