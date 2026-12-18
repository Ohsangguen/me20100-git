# ME20100 Final Project — SO-101 로봇팔 얼굴 추적 카메라

**Sanggeun Oh · 20220416** · 저장소 https://github.com/Ohsangguen/me20100-git

로봇팔 끝의 카메라가 움직이는 사람의 얼굴을 화면 가운데에 두도록 관절 각도를 계산하는 프로그램과, 그 시뮬레이션·테스트·평가다. 처음 보는 사람은 아래 순서로 읽으면 된다.

| 순서 | 파일 | 내용 |
|---|---|---|
| 1 | `Final_Report_KO.pdf`, `Final_Report_EN.pdf` | **결과 보고서** (한국어 / 영문, 내용 동일). 원본은 `face_tracker/REPORT.md`, `REPORT_en.md`이고 `face_tracker/REPORT.pdf`, `REPORT_en.pdf`와 같은 파일이다 |
| 2 | `face_tracker/README.md` | 실행 방법, 명령 목록, 파일별 역할 |
| 3 | `face_tracker/` | 소스 코드, 테스트(`tests/`), 입력 데이터(`data/`), 결과(`results/`), 그림(`figures/`), 브라우저 시뮬레이터(`web/`), Colab 노트북(`notebooks/`) |
| 참고 | `Guide_KO.pdf`, `Guide_EN.pdf` | **프로젝트 안내문**. 이 프로젝트의 범위, 가정, 요구사항을 설계 단계에서 직접 정리한 문서다(수업의 공식 안내문이 아니다). 원본은 `Project_Guide_KO.md`, `Project_Guide_EN.md` |
| 참고 | `PLAN.md` | 2026-11-02의 첫 기획안. 이후 설계가 바뀌었고, 최종 내용은 보고서를 따른다 |
| 참고 | `data/so101_new_calib.urdf` | SO-101 공식 URDF. `face_tracker/extract_urdf.py`가 여기서 로봇 파라미터를 추출한다 |

PDF 네 개는 제출 ZIP의 최상위 폴더에 있다. Git 저장소에는 원본 Markdown과 `face_tracker/REPORT*.pdf`가 있다.

## 바로 실행

```bash
cd face_tracker
pip install -r requirements.txt
python -m pytest tests                                   # 자동 테스트 전체
python main.py track --csv data/face_example.csv --real  # 궤적 파일 하나를 실험 설정으로 추적
```

나머지 명령(벤치마크, PINN 식별, 프로파일링, 그림 재생성)은 `face_tracker/README.md`에 있다.

## 변경 이력

`git log --oneline`으로 단계를 볼 수 있다: 설계(기획안, 안내문, URDF) → 시뮬레이터·제어기·테스트·벤치마크 → PINN 서보 식별과 제어기 반영 → 프로파일링과 보고서 정리 → 한계 보장과 입력 검증 보강 → 요구사항 충족 표, 재현 스크립트, 구조도 → 조준 오차 정의 수정(시각 t의 자세와 t의 얼굴)과 전체 재계산 → 관절값 보간, 입력 검사 보강, 보고서 축약 → 재현 확인 스크립트, McNemar 검정, 실물 기록 대조 표.
