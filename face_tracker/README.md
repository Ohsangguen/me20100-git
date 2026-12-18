# ME20100 Final Project — SO-101 로봇팔 얼굴 추적 카메라 시뮬레이터

**Sanggeun Oh · 20220416**

문서 구분: **결과 보고서** = `REPORT.pdf`(한국어), `REPORT_en.pdf`(영문). 상위 폴더의 `Final_Report_KO.pdf`, `Final_Report_EN.pdf`와 같은 파일이다. **안내문** = 상위 폴더의 `Guide_KO.pdf`, `Guide_EN.pdf`(프로젝트 범위와 요구사항을 설계 단계에서 직접 정리한 문서, 원본 `Project_Guide_KO.md`, `Project_Guide_EN.md`). 전체 파일 안내는 상위 폴더의 `README.md`.

SO-101 로봇팔(5축 + 그리퍼) 끝에 핸드폰을 달고, 움직이는 사람의 얼굴이 항상 카메라 화면 가운데에 오도록 관절 각도를 매 제어 주기마다 계산한다. 실제 로봇 없이 기구학 모델, 서보 모델, 카메라 모델, 가상 얼굴 궤적으로 시뮬레이션하고 추적 성능을 수치로 평가한다.

로봇은 사람이 어디로 갈지 모른다. 궤적은 **세계(world)**의 입력(파일)이고, 제어기는 두 가지 **인지(perception)** 중 하나로만 얼굴을 안다.

- `oracle` — 매 주기 얼굴의 3D 위치를 받는다(제어 법칙 개발·비교용, 잡음·누락 옵션).
- `camera` — 핸드폰 카메라의 얼굴 **검출**(픽셀 위치 u, v와 얼굴 폭 픽셀)만 받는다. 카메라 프레임률(기본 18 fps)로 찍히고, 지연 L(기본 0.3 s) 뒤에 도착하며, 얼굴이 화면 안에 있을 때만 검출된다. 제어기는 자기 관절 읽기 이력으로 3D를 복원하고, 속도를 추정해 지연을 외삽하며, 얼굴을 놓치면 코스팅→정지→분실 판정→어깨 스캔으로 다시 찾는다. 실물 SO-101 + 아이폰 실험(2026-11-03, 기록은 `data/real_sessions/`)의 설정과 관측값(18 fps, 0.30 s, 45°/s, 250°/s², 검출 ~90 %)을 `--real` 프리셋으로 둔다.

## 실행

```bash
pip install -r requirements.txt                    # 허용 범위. 결과를 만든 정확한 버전은 requirements-lock.txt
python -m pytest tests -v                          # 자동 테스트 (저장된 출력: results/test_report.txt)
python mutation_check.py                           # 테스트가 일부러 심은 버그를 잡는지 확인
python reproduce_check.py                          # 저장된 벤치마크 행을 다시 돌려 모든 필드가 같은지 확인 (--rows로 행 수)

python main.py fk --q 0 -30 40 20 0                # 관절 각도(deg) → 카메라 위치·광축
python main.py point --face 1.0 0.3 0.5            # 얼굴(m)을 겨누는 관절 각도 (역기구학)
python main.py track --trajectory lateral --strategy predictive --plot figures/lateral.png --animate figures/lateral.gif
python main.py track --trajectory line --speed 1.5 --strategy ik --tau 0.1 --rate 15 --plot figures/line.png
python main.py track --trajectory lateral --perception camera --latency 0.3 --fps 18      # 카메라 인지
python main.py track --csv data/face_example.csv --real                                   # 궤적 파일(채점자 CSV를 이 자리에) + 실험 설정
python main.py track --trajectory wander --speed 0.5 --perception camera --latency 0.1    # 3차원 자유 이동 (얼굴을 4 s쯤 뒤에 찾는다. 판정은 그 뒤 구간만 본다)
python main.py benchmark --n 100 --seed 2026 --min-duration 10 --out results/benchmark_seed2026.csv   # oracle: 궤적 100 × 전략 3 × 지연 3 × 주기 3
python main.py benchmark --n 100 --seed 2026 --perception camera --taus 0.05 --rates 30 --latencies 0 0.1 0.3 0.5 --fps 18 --min-duration 10 --out results/benchmark_camera_seed2026.csv
python main.py benchmark --n 100 --seed 2026 --real --taus 0.08 0.2 --rates 30 --latencies 0.1 0.3 --min-duration 10 --out results/benchmark_real_tau_seed2026.csv
python main.py benchmark --n 100 --seed 2026 --strategies ik predictive --taus 0.05 --rates 30 --start-in-view --perception camera --latencies 0 --fps 30 --min-duration 10 --out results/benchmark_camera_inview_lat0_fps30_seed2026.csv   # 극한 경우: camera를 oracle에 맞춤

python main.py identify --session data/real_sessions/track_20261103_014608.csv            # PINN으로 서보 시정수 식별 (PyTorch 필요, 노트북 CPU에서 약 2~4분)
python pinn_experiments.py                         # PINN 실험 4종 → results/pinn_servo_summary.txt, figures/pinn_*.png (Colab CPU 약 15분)
python tau_study.py                                # 식별된 τ를 제어기에 넣었을 때의 추적 정확도 → results/tau_study_summary.txt
python factor_isolation.py                         # 실험 설정에서 한 요인씩 이상화 → results/factor_isolation.txt
python model_error_study.py                        # 제어기 모델 오차(화각, 장착 각도, 지연)의 영향 → results/model_error_study.txt
python real_log_stats.py                           # 실물 세션 기록의 검출·영상 오차·명령 속도 통계 → results/real_log_stats.txt
python main.py track --trajectory lateral --speed 1.0 --strategy predictive --tau 0.2 --tau-model 0.08   # 식별 전 가정: FAIL
python main.py track --trajectory lateral --speed 1.0 --strategy predictive --tau 0.2                    # PINN 값: SUCCESS
python profile_run.py                              # 계산 시간과 프로파일링 → results/profile_summary.txt
python make_figures.py                             # figures/ 의 예시 그림 전부 다시 만들기
```

- 좌표: 베이스 원점, x 앞, y 왼쪽, z 위(m). 각도 입력은 deg, 내부는 rad.
- `--strategy`: `ik`(매 주기 역기구학 재계산), `jacobian`(자코비안 속도 제어), `predictive`(얼굴 속도로 지연만큼 앞을 겨냥). `--tau` 서보 지연 시정수(s), `--rate` 제어 주기(Hz), `--max-velocity`·`--accel` 관절 속도·가속도 한계.
- `--perception camera` 옵션: `--fps`, `--latency`, `--pixel-noise`, `--size-noise`, `--detect-prob`, `--order`(1 등속 / 2 등가속 외삽), `--no-latency-compensation`, `--coast`, `--lost-after`, `--no-scan`, `--deadband`, 제어기 모델 오차 `--fov-scale`·`--mount-error`·`--latency-error`. `--real`은 실험 설정 프리셋.
- 궤적: `static`, `line`, `lateral`, `stop_go`, `circle`, `waypoints`, `approach`(앞뒤), `bob`(상하), `wander`(3차원), `diagonal`, `random`, 또는 `--csv`(열 t,x,y,z; 열 순서 임의, `#` 주석, 불규칙 샘플링 허용; 시각은 증가해야 하며 같은 시각의 중복은 거부; 첫 행 시각이 0이 됨). 제어기는 파일을 읽지 않는다.
- `--tau`는 세계(서보)의 참 시정수, `--tau-model`은 제어기가 믿는 값(생략하면 참값). `--real`의 τ는 PINN으로 식별한 0.20 s.
- 판정: 얼굴이 처음 화면에 들어온 뒤 1 s부터 끝까지가 평가 구간이다. 이 구간이 2 s 이상이고 화면 이탈 ≤ 1 %, rms 조준 오차 ≤ 3° 이면 SUCCESS(구간이 2 s 미만이면 판정 불가로 FAIL). 벤치마크는 오차와 무관하게 화면 이탈 ≤ 1 %인 실행의 비율(in view)과, 궤적 앞에 붙인 정지 구간을 빼고 움직이는 구간만으로 내린 판정(moving)도 함께 적는다. 궤적 k의 난수는 (seed, k) 쌍으로 만들므로 시드가 다르면 궤적이 겹치지 않는다. `benchmark`의 `--out`을 생략하면 `results/benchmark_n<n>_seed<seed>.csv`에 쓴다. 출력에 획득 시각, 3° 도달 시각, 분실 비율, 검출 도착 비율을 함께 찍는다.
- 로봇 파라미터는 `data/so101.json`이고 `extract_urdf.py`로 공식 URDF(`../data/so101_new_calib.urdf`)에서 추출했다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `extract_urdf.py` | URDF → `data/so101.json` (링크 원점, 관절 축·한계, 카메라 장착 오프셋, 속도 한계) |
| `kinematics.py` | Part I. 회전 행렬, 정기구학, 기하 자코비안, 핀홀 카메라 모델, 추적 과제 오차와 해석 자코비안 |
| `ik.py` | Part II. 댐핑 최소제곱 역기구학, 영공간 2차 목표, 관절 한계, 전역 초기 탐색 |
| `perception.py` | Part III-b. 세계 쪽 `CameraModel`(프레임률·지연·화면 안 조건·검출 확률·픽셀 잡음), 제어기 쪽 `FaceEstimator`(촬영 시각 관절값으로 3D 복원, 최소제곱 속도, 지연 외삽, 코스팅·분실) |
| `tracker.py` | Part III. 세 가지 제어 전략, 과제 우선 속도·가속도 한계, 1차 지연 서보 모델, oracle 측정 모델, camera 모드(분실 시 확장 스캔, 데드밴드, 제어기 모델 오차) |
| `trajectories.py` | 얼굴 궤적 생성기(정지, 직선, 좌우, 급정지, 원호, 랜덤 경유점, 앞뒤 접근, 상하, 3차원 자유 이동, 대각선, CSV) |
| `simulate.py` | 세계 루프(궤적 → 카메라 → 제어기 → 서보 → 기록)와 지표(rms 오차, 획득·3° 도달 시각, 화면 이탈률, 포화율, 분실률, 추정 오차, 계산 시간) |
| `benchmark.py` | Part IV. 랜덤 궤적 × 전략 × 지연 × 주기 (× 카메라 지연 × fps) 격자 → `results/*.csv`, 요약 |
| `pinn_servo.py` | **PINN**: 서보 ODE τ q̇ + q = u의 시정수 τ를 실물 세션 기록에서 식별(τ가 학습 파라미터인 역문제), 데이터 전용 NN 기준선, ODE 해석해, 최소제곱 기준선 |
| `pinn_experiments.py` | PINN 실험: 합성 검증, 실물 세션 3개 식별, 희소 데이터 NN 대 PINN, 교차 검증 |
| `profile_run.py` | 추적 1회의 계산 시간(주기당 ms), cProfile 병목 분석, 긴 작업의 기록된 시간 |
| `tau_study.py` | 식별된 τ가 추적 정확도에 주는 효과(같은 궤적 100개, 제어기 τ 0.08 s 대 0.20 s) |
| `factor_isolation.py` | 실험 설정에서 서보 속도, 서보 지연, 프레임률, 잡음, 검출 지연을 하나씩 이상화했을 때의 성공 수(시드 2개의 느린 궤적 67개, 95 % 신뢰구간과 같은 궤적끼리의 정확 McNemar 검정 포함), 실물 기록에 맞춘 서보 속도·검출률(90°/s, 10 fps) 변형, 화면 안 주기만의 rms(실물 기록과 비교용) |
| `model_error_study.py` | 제어기의 카메라 모델(화각, 장착 각도)과 지연 값(−0.1~+0.2 s)을 하나씩 틀리게 했을 때의 성공 수 |
| `real_log_stats.py` | 실물 세션 기록 3개의 통계(검출 비율, 영상 오차, 명령 속도). 시뮬레이션의 실험 설정과 크기를 비교하는 데 쓴다 |
| `notebooks/pinn_servo_colab.ipynb` | Google Colab에서 "모두 실행"하면 되는 PINN 학습 노트북(모듈과 세션 기록 내장). Colab CPU에서 실행한 출력과 그림이 저장되어 있다 |
| `visualize.py`, `make_figures.py` | 오차·카메라 뷰·관절 그래프, 3D 애니메이션(GIF); 예시 그림, 구조도(`figures/architecture.png`), 벤치마크 요약 그림(`figures/benchmark_overview.png`) 일괄 생성 |
| `web/` | 브라우저 대화형 시뮬레이터: `face_tracker_sim.html`(3D 팔·카메라 화면·그래프·관절 바, 마우스로 얼굴 끌기, CSV 파일 입력, oracle/camera 전환), `engine.js`(Python 엔진의 JS 포팅), `engine_cli.js`(node용, 테스트에서 사용) |
| `main.py` | CLI (`fk`, `point`, `track`, `benchmark`, `identify`) |
| `tests/` | `test_kinematics.py`(단위 27), `test_ik.py`(단위 14), `test_trajectories.py`(단위 13), `test_perception.py`(단위 15), `test_pinn_servo.py`(단위 11, PyTorch 없으면 4개 건너뜀), `test_tracker.py`(통합 29), `test_camera_tracking.py`(통합 13), `test_system.py`(시스템 35), `test_grader_files.py`(시스템 9), `test_web_engine.py`(JS 엔진 = Python 엔진 14, node 필요) |
| `mutation_check.py` | 변이 검사 (35종) |
| `reproduce_check.py` | 저장된 벤치마크 13종의 행을 다시 돌려 `compute_ms`(시계 시간)를 뺀 모든 필드를 비교 (P2) |
| `data/`, `results/`, `figures/` | 로봇 파라미터·예시 궤적(`face_example.csv`, 뒤에서 걸어 들어오는 `face_from_behind.csv`), 실물 팔 세션 기록(`real_sessions/`, 열 t, pan_cmd, pan_present 등), 결과 CSV와 요약, 그림과 애니메이션(`figures/README_figures.txt`에 각 그림의 명령과 출력) |

## 브라우저 시뮬레이터 (`web/face_tracker_sim.html`)

`web/face_tracker_sim.html`을 더블클릭하면 서버 없이 열린다(같은 폴더의 `engine.js`를 읽음). 3D 뷰(드래그 회전·휠 확대, 제어기의 추정 얼굴을 빈 원으로 표시), 카메라 화면(화각 사각형, 3° 목표 원, 지연된 검출 상자, 예측 목표점, SCANNING/COASTING 표시), 조준 오차·관절 각도 그래프, 관절 범위 바(속도 포화·범위 한계), Python `main.py track`과 같은 형식의 판정이 실시간으로 갱신된다. 궤적 11종 + `manual`(평면도에서 마우스로 얼굴 끌기) + `csv`(채점자 파일 업로드), 전략 3종, oracle/camera 인지, 제어 주기·서보 지연·v_max·가속도·κ·lead·카메라 fps·지연·픽셀 잡음·검출 확률·코스팅·모델 오차를 모두 바꿀 수 있고, 실행 기록과 얼굴 궤적을 CSV로 내려받아 `python main.py track --csv`로 Python에서 재생할 수 있다.

URL 매개변수로 설정을 지정할 수 있다: `face_tracker_sim.html?kind=lateral&perception=camera&latency=300&run=1` (`run=1` 즉시 끝까지 계산, `play=1` 자동 재생).

`engine.js`는 Python 모듈을 같은 수식·상수·반복 순서로 옮긴 것이며, `tests/test_web_engine.py`가 node로 oracle 6종 + camera 5종 + CSV + 획득 케이스를 실행해 Python과 관절 각도 1e−6 rad 안에서 일치함을 확인한다(node가 없으면 건너뜀). 잡음·누락은 난수 생성기가 달라 통계적으로만 같다.

## PINN: 실물 기록으로 서보 모델 식별

예측 제어는 서보 시정수 τ만큼 앞을 겨냥하므로 τ가 틀리면 조준이 뒤처진다. 처음 가정은 0.08 s였다. `pinn_servo.py`는 실물 SO-101의 추적 세션(명령 각도와 실제 각도)에 물리 정보 신경망을 맞춰 τ를 찾는다: 신경망 q_θ(t), 손실 = 서보 방정식 잔차(자동 미분) + 초기 조건 + 측정 데이터, τ는 학습 파라미터.

| 결과 | 값 |
|---|---|
| 합성 데이터(참 τ 0.10 / 0.20 / 0.30 s) | 0.0995 / 0.2003 / 0.2995 s |
| 실물 세션 3개 | 0.244 / 0.187 / 0.176 s, 평균 **0.20 s** (최소제곱 0.245 / 0.195 / 0.175 s와 일치) |
| 희소 데이터(8개 중 1개), 빠진 지점 오차 | NN 11.6° / 4.3° / 2.6°, 선형 보간 0.69° / 1.34° / 0.13° → PINN 0.47° / 1.01° / 0.13° (PINN은 τ도 함께 식별) |
| 제어기에 반영했을 때(oracle, 서보 3 rad/s, 궤적 100개) | 성공 55 % → 84 %, 안정 후 오차 4.55° → 2.79° |

자세한 내용은 `REPORT.pdf` 6절, 수치는 `results/pinn_servo_summary.txt`와 `results/tau_study_summary.txt`.

## 버전 관리

Git으로 관리한다. 저장소: https://github.com/Ohsangguen/me20100-git . `git log --oneline`으로 단계를 볼 수 있다: 설계(기획안, 안내문, URDF) → 시뮬레이터·제어기·테스트·벤치마크 → PINN 서보 식별과 제어기 반영 → 프로파일링, 알고리즘 선택 근거, 보고서 정리 → 요구사항 충족 표, 재현 스크립트, 구조도 → 조준 오차 정의 수정과 전체 재계산 → 관절값 보간, 입력 검사 보강, 보고서 축약 → 재현 확인 스크립트, McNemar 검정, 실물 기록 대조 표.

## 과제 채점 항목 대응 (공식 안내의 7개 항목)

| 항목 | 위치 |
|---|---|
| 1. 문제 정의와 요구사항 | `REPORT.md` 1절 (입력·출력·가정·판정, 요구사항 C1, F1~F4, A1, P1, P2와 수치 목표) |
| 2. 프로그램 설계와 코드 구조 | 위 파일 구성 표, `REPORT.md` 2절 (모듈 책임, 데이터 흐름, 월드·제어기 분리), 3절 (알고리즘 선택 근거) |
| 3. 구현과 정확성 | `kinematics.py`, `ik.py`, `perception.py`, `tracker.py`, `simulate.py`, `web/engine.js`, `REPORT.md` 5절 결과 |
| 4. 테스트와 검증 | 단위: `tests/test_kinematics.py`, `tests/test_ik.py`, `tests/test_trajectories.py`, `tests/test_perception.py`, `tests/test_pinn_servo.py` / 통합: `tests/test_tracker.py`, `tests/test_camera_tracking.py` / 시스템: `tests/test_system.py`, `tests/test_grader_files.py`, `tests/test_web_engine.py`, `benchmark.py` / 검증: `REPORT.md` 4~5절 (해석해, 극한 경우, 독립 계산, 요인 분리, 모델 오차), `mutation_check.py` |
| 5. 코드 품질과 재현성 | 위 실행 방법, `REPORT.md` 9절, `results/` 기록, Git 이력 |
| 6. 이해와 공학적 판단 | `REPORT.md` 3절 (알고리즘 선택 근거), 6절 (서보 식별), 7절 (계산 시간과 프로파일링), 8절 (한계) |
| 7. 최종 문서 | `REPORT.pdf` (한국어), `REPORT_en.pdf` (영문) |
