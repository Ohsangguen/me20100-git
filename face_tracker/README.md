# ME20100 Final Project — SO-101 로봇팔 얼굴 추적 카메라 시뮬레이터

**Sanggeun Oh · 20220416**

SO-101 로봇팔(5축 + 그리퍼) 끝에 핸드폰을 달고, 움직이는 사람의 얼굴이 항상 카메라 화면 가운데에 오도록 관절 각도를 매 제어 주기마다 계산한다. 실제 로봇 없이 기구학 모델, 서보 모델, 카메라 모델, 가상 얼굴 궤적으로 시뮬레이션하고 추적 성능을 수치로 평가한다.

로봇은 사람이 어디로 갈지 모른다. 궤적은 **세계(world)**의 입력(파일)이고, 제어기는 두 가지 **인지(perception)** 중 하나로만 얼굴을 안다.

- `oracle` — 매 주기 얼굴의 3D 위치를 받는다(제어 법칙 개발·비교용, 잡음·누락 옵션).
- `camera` — 핸드폰 카메라의 얼굴 **검출**(픽셀 위치 u, v와 얼굴 폭 픽셀)만 받는다. 카메라 프레임률(기본 18 fps)로 찍히고, 지연 L(기본 0.3 s) 뒤에 도착하며, 얼굴이 화면 안에 있을 때만 검출된다. 제어기는 자기 관절 읽기 이력으로 3D를 복원하고, 속도를 추정해 지연을 외삽하며, 얼굴을 놓치면 코스팅→정지→분실 판정→어깨 스캔으로 다시 찾는다. 실물 SO-101 + 아이폰 실험(2026-11-03, `lerobot_tools/track_face_real.py`)에서 측정한 값(18 fps, 0.30 s, 45°/s, 250°/s², 검출 ~90 %)을 `--real` 프리셋으로 둔다.

## 실행

```bash
pip install -r requirements.txt
python -m pytest tests -v                          # 자동 테스트, results/test_report.txt
python mutation_check.py                           # 테스트가 일부러 심은 버그를 잡는지 확인

python main.py fk --q 0 -30 40 20 0                # 관절 각도(deg) → 카메라 위치·광축
python main.py point --face 1.0 0.3 0.5            # 얼굴(m)을 겨누는 관절 각도 (역기구학)
python main.py track --trajectory lateral --strategy predictive --plot figures/lateral.png --animate figures/lateral.gif
python main.py track --trajectory line --speed 1.5 --strategy ik --tau 0.1 --rate 15 --plot figures/line.png
python main.py track --trajectory lateral --perception camera --latency 0.3 --fps 18      # 카메라 인지
python main.py track --csv data/face_example.csv --real                                   # 궤적 파일(채점자 CSV를 이 자리에) + 실측 설정
python main.py track --trajectory wander --speed 0.5 --perception camera --latency 0.1    # 3차원 자유 이동
python main.py benchmark --n 100 --seed 2026                                              # oracle: 궤적 100 × 전략 3 × 지연 3 × 주기 3
python main.py benchmark --n 100 --seed 2026 --perception camera --taus 0.05 --rates 30 --latencies 0 0.1 0.3 0.5 --fps 18 --min-duration 10
python main.py benchmark --n 100 --seed 2026 --real --taus 0.08 --rates 30 --latencies 0.1 0.3 --min-duration 10

```

- 좌표: 베이스 원점, x 앞, y 왼쪽, z 위(m). 각도 입력은 deg, 내부는 rad.
- `--strategy`: `ik`(매 주기 역기구학 재계산), `jacobian`(자코비안 속도 제어), `predictive`(얼굴 속도로 지연만큼 앞을 겨냥). `--tau` 서보 지연 시정수(s), `--rate` 제어 주기(Hz), `--max-velocity`·`--accel` 관절 속도·가속도 한계.
- `--perception camera` 옵션: `--fps`, `--latency`, `--pixel-noise`, `--size-noise`, `--detect-prob`, `--order`(1 등속 / 2 등가속 외삽), `--no-latency-compensation`, `--coast`, `--lost-after`, `--no-scan`, `--deadband`, 제어기 모델 오차 `--fov-scale`·`--mount-error`·`--latency-error`. `--real`은 실측 프리셋.
- 궤적: `static`, `line`, `lateral`, `stop_go`, `circle`, `waypoints`, `approach`(앞뒤), `bob`(상하), `wander`(3차원), `diagonal`, `random`, 또는 `--csv`(열 t,x,y,z; 열 순서 임의, `#` 주석, 불규칙 샘플링 허용; 첫 행 시각이 0이 됨). 제어기는 파일을 읽지 않는다.
- 판정: 얼굴이 처음 화면에 들어온 뒤 1 s부터 화면 이탈 ≤ 1 % 이고 rms 조준 오차 ≤ 3° 이면 SUCCESS. 출력에 획득 시각, 3° 도달 시각, 분실 비율, 검출 도착 비율을 함께 찍는다.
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
| `web/` | 브라우저 대화형 시뮬레이터: `face_tracker_sim.html`(3D 팔·카메라 화면·그래프·관절 바, 마우스로 얼굴 끌기, CSV 파일 입력, oracle/camera 전환), `engine.js`(Python 엔진의 JS 포팅), `engine_cli.js`(node용, 테스트에서 사용) |
| `main.py` | CLI (`fk`, `point`, `track`, `benchmark`) |
| `tests/` | `test_kinematics.py`(단위 27), `test_ik.py`(단위 14), `test_trajectories.py`(단위 12), `test_perception.py`(단위 12), `test_tracker.py`(통합 16), `test_camera_tracking.py`(통합 13), `test_system.py`(시스템 5), `test_grader_files.py`(시스템 8), `test_web_engine.py`(JS 엔진 = Python 엔진 14, node 필요) |
| `mutation_check.py` | 변이 검사 (21종) |
| `data/`, `results/`, `figures/` | 로봇 파라미터·예시 궤적(`face_example.csv`, 뒤에서 걸어 들어오는 `face_from_behind.csv`), 결과 CSV와 요약, 그림과 애니메이션(`figures/README_figures.txt`에 각 그림의 명령과 출력) |

## 브라우저 시뮬레이터 (`web/face_tracker_sim.html`)

`web/face_tracker_sim.html`을 더블클릭하면 서버 없이 열린다(같은 폴더의 `engine.js`를 읽음). 3D 뷰(드래그 회전·휠 확대, 제어기의 추정 얼굴을 빈 원으로 표시), 카메라 화면(화각 사각형, 3° 목표 원, 지연된 검출 상자, 예측 목표점, SCANNING/COASTING 표시), 조준 오차·관절 각도 그래프, 관절 범위 바(속도 포화·범위 한계), Python `main.py track`과 같은 형식의 판정이 실시간으로 갱신된다. 궤적 11종 + `manual`(평면도에서 마우스로 얼굴 끌기) + `csv`(채점자 파일 업로드), 전략 3종, oracle/camera 인지, 제어 주기·서보 지연·v_max·가속도·κ·lead·카메라 fps·지연·픽셀 잡음·검출 확률·코스팅·모델 오차를 모두 바꿀 수 있고, 실행 기록과 얼굴 궤적을 CSV로 내려받아 `python main.py track --csv`로 Python에서 재생할 수 있다.

URL 매개변수로 설정을 지정할 수 있다: `face_tracker_sim.html?kind=lateral&perception=camera&latency=300&run=1` (`run=1` 즉시 끝까지 계산, `play=1` 자동 재생).

`engine.js`는 Python 모듈을 같은 수식·상수·반복 순서로 옮긴 것이며, `tests/test_web_engine.py`가 node로 oracle 6종 + camera 5종 + CSV + 획득 케이스를 실행해 Python과 관절 각도 1e−6 rad 안에서 일치함을 확인한다(node가 없으면 건너뜀). 잡음·누락은 난수 생성기가 달라 통계적으로만 같다.

## 과제 항목 대응 (발표 자료의 5개 영역)

| 영역 | 위치 |
|---|---|
| 문제 정의 | `REPORT.md` 1절 |
| 코드 구조 | 위 표, `REPORT.md` 2절 |
| 단위 테스트 | `tests/test_kinematics.py`, `tests/test_ik.py`, `tests/test_trajectories.py`, `tests/test_perception.py` |
| 통합 테스트 | `tests/test_tracker.py`, `tests/test_camera_tracking.py` |
| 시스템 테스트 | `tests/test_system.py`, `tests/test_grader_files.py`, `tests/test_web_engine.py`, `benchmark.py` |
