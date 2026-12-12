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

## 3. Usage

### CLI 비교 실행 (`run_demo.py`)

샘플 이미지 경로를 `--image` 인자로 전달하면 `clearvision-team05`의 자동 추천 파이프라인을 적용한 뒤, 전처리 전(Before)과 후(After)의 객체 탐지 수치(탐지 객체 수, 평균 신뢰도)를 터미널에 출력하고 나란히 비교한 이미지를 `outputs/<파일명>_comparison.jpg`에 저장합니다.

```bash
# 저조도 야간 도로
python run_demo.py --image samples/night_road.jpg

# 저조도 야간 보행자 거리
python run_demo.py --image samples/night_pedestrian.jpg

# 안개 낀 도로
python run_demo.py --image samples/foggy_road.jpg
```

### 인터랙티브 웹 UI 데모 (`app.py`)

Streamlit 웹 앱을 실행하면 브라우저에서 `samples/` 이미지를 선택하거나 직접 이미지를 업로드하여, `analyze_image` 진단 결과와 전처리 파라미터(`gamma`, `clip_limit`, `d`, `omega`)를 실시간으로 조절하며 Before / After 객체 탐지 결과를 비교할 수 있습니다.

```bash
streamlit run app.py
```

---

## 4. Sample Images & Demo Results

### 샘플 이미지 목록 및 출처

모든 테스트 이미지는 `samples/` 디렉토리에 가로 1024px 이하의 경량 `.jpg` 파일로 포함되어 있으며, 공개 라이선스 이미지를 사용했습니다.

| 파일명 | 환경 | 출처 (Wikimedia Commons) | 라이선스 |
| :--- | :--- | :--- | :--- |
| `samples/night_road.jpg` | 저조도 야간 도심 도로 | [Omotesando Avenue at sunset from pedestrian bridge, Jingumae, Shibuya, Tokyo](https://commons.wikimedia.org/wiki/File:Omotesando_Avenue_at_sunset_from_pedestrian_bridge,_Jingumae,_Shibuya,_Tokyo.jpg) | CC BY 4.0 |
| `samples/night_pedestrian.jpg` | 저조도 야간 보행자 거리 | [Dionysiou Areopagitou Pedestrian Street at night on March 23, 2020](https://commons.wikimedia.org/wiki/File:Dionysiou_Areopagitou_Pedestrian_Street_at_night_on_March_23,_2020.jpg) | CC BY-SA 4.0 |
| `samples/foggy_road.jpg` | 안개 낀 도로 | [Car on Keys View Road driving through fog (24079400489)](https://commons.wikimedia.org/wiki/File:Car_on_Keys_View_Road_driving_through_fog_(24079400489).jpg) | Public Domain |

### Before vs After 객체 탐지 비교 결과

`Faster R-CNN MobileNetV3` (`score_threshold=0.50`) 기준, `run_demo.py` 실행 결과입니다.

| 샘플 이미지 | 자동 추천 파이프라인 (`recommend_pipeline`) | Before 탐지 수 (평균 신뢰도) | After 탐지 수 (평균 신뢰도) | 변화량 |
| :--- | :--- | :---: | :---: | :---: |
| `samples/night_road.jpg` | `adjust_gamma` → `denoise_bilateral` | 26개 (73.48%) | **32개** (68.99%) | **+6개** / -4.49%p |
| `samples/night_pedestrian.jpg` | `adjust_gamma` → `denoise_bilateral` | 0개 (0.00%) | **1개 (73.90%)** | **+1개 / +73.90%p** |
| `samples/foggy_road.jpg` | `dehaze_dark_channel` | 1개 (55.15%) | 1개 (**73.98%**) | +0개 / **+18.83%p** |

#### 1) 저조도 야간 도심 도로 (`night_road.jpg`)
![Night Road Comparison](assets/night_road_comparison.jpg)

#### 2) 저조도 야간 보행자 거리 (`night_pedestrian.jpg`)
![Night Pedestrian Comparison](assets/night_pedestrian_comparison.jpg)

#### 3) 안개 낀 도로 (`foggy_road.jpg`)
![Foggy Road Comparison](assets/foggy_road_comparison.jpg)

---

## 5. Dependencies & License Compatibility

본 프로젝트는 **MIT License**를 따르며, 모든 의존성 패키지는 MIT와 호환되는 허용적(Permissive) 라이선스만 사용합니다.

- `clearvision-team05==0.1.0` (MIT License) — 저조도·안개 이미지 전처리 파이프라인
- `torch>=2.0.0`, `torchvision>=0.15.0` (BSD-3-Clause) — 사전학습 객체 탐지 모델
- `streamlit>=1.30.0` (Apache 2.0) — 인터랙티브 웹 데모 UI
- `Pillow>=10.0.0` (MIT-CMU), `numpy>=1.26.0` (BSD-3-Clause) — 이미지·배열 처리

---

## 6. Team (`oss26-team-05`)

- 이승준 (`@seungjun0307`)
- 김원 (`@kimw0n`)
- 배건영 (`@logan01023-lgtm`)
- 정성태 (`@asnm0926-wq`)
- 정준오 (`@Dahlia-ui`)
