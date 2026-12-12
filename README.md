# ClearVision Sample App (`team05-sample`)

PyPI에 배포된 저조도·안개 이미지 전처리 라이브러리 [`clearvision-team05`](https://pypi.org/project/clearvision-team05/)를 활용하여, **전처리 전(Before)과 후(After)의 AI 객체 탐지(Object Detection) 성능 차이를 정량적·시각적으로 비교하는 샘플 애플리케이션**입니다.

- **Library Repository**: https://github.com/oss26-team-05/team05-library
- **PyPI Package**: https://pypi.org/project/clearvision-team05/

---

## 1. What it does

야간 도로, 어두운 골목, 안개 낀 환경에서 촬영된 이미지는 조도 부족과 대비 저하로 인해 사전학습된 AI 객체 탐지 모델이 차량·보행자 등을 놓치는 문제가 발생합니다.

`team05-sample`은 `clearvision-team05` 라이브러리의 자동 추천 파이프라인(`recommend_pipeline`) 및 개별 전처리 함수(`adjust_gamma`, `apply_clahe`, `denoise_bilateral`, `dehaze_dark_channel`)를 적용한 뒤, `torchvision` 기반 객체 탐지 모델(`Faster R-CNN MobileNetV3`)로 **전처리 전/후 탐지 결과(바운딩 박스, 탐지 객체 수, 평균 신뢰도)**를 나란히 비교해 줍니다.

---

## 2. Installation

```bash
git clone https://github.com/oss26-team-05/team05-sample.git
cd team05-sample
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> `clearvision-team05`는 소스코드를 복사하지 않고 PyPI에서 `pip install`로 설치하여 `from team05 import ...` 형태로 임포트합니다.

---

## 3. Usage (Planned)

- **CLI 비교 실행**: `python run_demo.py --image samples/night_road.jpg`
- **웹 UI 데모 실행**: `streamlit run app.py`

*(각 모듈 구현 PR 머지 후 상세 실행 예시 및 Before/After 결과 이미지가 추가될 예정입니다.)*

---

## 4. Dependencies & License Compatibility

본 프로젝트는 **MIT License**를 따르며, 모든 의존성 패키지는 MIT와 호환되는 허용적(Permissive) 라이선스만 사용합니다.

- `clearvision-team05==0.1.0` (MIT License) — 저조도·안개 이미지 전처리 파이프라인
- `torch>=2.0.0`, `torchvision>=0.15.0` (BSD-3-Clause) — 사전학습 객체 탐지 모델
- `streamlit>=1.30.0` (Apache 2.0) — 인터랙티브 웹 데모 UI
- `Pillow>=10.0.0` (MIT-CMU), `numpy>=1.26.0` (BSD-3-Clause) — 이미지·배열 처리

---

## 5. Team (`oss26-team-05`)

- 이승준 (`@seungjun0307`)
- 김원 (`@kimw0n`)
- 배건영 (`@logan01023-lgtm`)
- 정성태 (`@asnm0926-wq`)
- 정준오 (`@Dahlia-ui`)
