# 📄 DocScan — OpenCV 문서 스캐너

> 제작: 이효찬 (202634000) · 멤버별 독립 프로젝트

## 프로젝트 개요

종이 문서를 휴대폰으로 비스듬히 찍으면 사진에 책상 배경이 섞이고, 문서가 사다리꼴로 기울고, 조명 때문에 그림자가 생깁니다.
**DocScan**은 OpenCV를 이용해 이 사진을 자동으로 **스캔본처럼** 바꿔 주는 오픈소스 도구입니다.

1. **문서 검출** — Canny 엣지 + 외곽선(contour) 검출로 종이의 네 꼭짓점을 찾습니다.
2. **원근 보정** — 네 꼭짓점을 직사각형으로 펴는 원근 변환(perspective transform)을 적용합니다.
3. **스캔 보정** — 그림자를 제거하고 흑백 / 회색조 / 컬러 중 원하는 방식으로 선명하게 만듭니다.
4. **저장** — 결과를 PNG 또는 PDF로 내려받습니다.

웹 화면(Streamlit)과 명령줄(CLI) 두 가지 방법으로 사용할 수 있습니다.

## 데모

왼쪽: 원본 사진에서 찾은 문서 테두리(초록 선, 빨간 점) / 오른쪽: 흑백 스캔 결과

![DocScan 데모](docs/demo.png)

> 데모 사진은 `samples/make_sample.py`로 만든 가상 문서 사진입니다(기울어진 종이 + 나무 책상 + 조명 그림자).

## 사용한 패키지와 버전

| 패키지 | 용도 | 확인한 버전 |
| --- | --- | --- |
| Python | 실행 환경 | 3.10 이상 (3.13에서 확인) |
| opencv-python-headless | 엣지·외곽선 검출, 원근 변환, 이진화 | 5.0.0 (4.8 이상) |
| numpy | 좌표·행렬 계산 | 2.5 (1.24 이상) |
| Pillow | PDF 저장 | 13.0 (10.0 이상) |
| streamlit | 웹 화면 | 1.68 (1.50 이상) |
| pytest | 테스트 | 9.1 (7.0 이상) |

설치:

```bash
pip install -r requirements.txt
```

## 실행 방법

이 폴더(`hyochan-docscanner`)에서 실행합니다.

```bash
# 1) 가상환경 (선택)
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 2) 패키지 설치
pip install -r requirements.txt
```

### 웹 화면

```bash
python -m streamlit run app.py
```

브라우저에서 `http://localhost:8501`이 열리면 사진을 올리거나, 사이드바의 **‘예시 사진으로 해보기’**를 체크하세요.
보정 방식을 고르면 원본과 결과가 나란히 보이고, **PNG로 저장 / PDF로 저장** 버튼으로 내려받을 수 있습니다.

### 명령줄

```bash
python cli.py samples/sample.jpg -o scanned.png --mode bw
python cli.py samples/sample.jpg -o scanned.pdf --mode gray --preview check.jpg
```

| 옵션 | 설명 |
| --- | --- |
| `-o, --output` | 저장 경로 (`.png`, `.jpg`, `.pdf`) |
| `--mode` | `bw`(흑백 스캔, 기본) / `gray`(회색조) / `color`(컬러) |
| `--preview` | 찾은 테두리를 그린 확인용 이미지 저장 |

### 패키지로 사용

```python
import cv2
from docscan import scan

result = scan(cv2.imread("photo.jpg"), mode="bw")
print(result.found)                       # 문서를 찾았는지
cv2.imwrite("scanned.png", result.scanned)
```

### 테스트

```bash
python -m pytest -q
```

## 폴더 구조

```text
hyochan-docscanner/
├── docscan/              # 직접 만든 패키지 (custom module)
│   ├── __init__.py
│   ├── detect.py         # 문서 꼭짓점 검출
│   ├── warp.py           # 원근 변환
│   ├── enhance.py        # 그림자 제거·이진화 보정
│   └── pipeline.py       # 전체 과정 실행 + 결과 표시
├── app.py                # Streamlit 웹 화면
├── cli.py                # 명령줄 실행
├── samples/
│   ├── make_sample.py    # 가상 문서 사진 생성
│   └── sample.jpg
├── tests/test_scanner.py # pytest 테스트
├── docs/demo.png         # README 데모 이미지
└── requirements.txt
```

## 동작 원리

| 단계 | 사용한 OpenCV 함수 |
| --- | --- |
| 축소·흑백·블러 | `resize`, `cvtColor`, `GaussianBlur` |
| 엣지 검출 | `Canny` (밝기 중앙값으로 임계값 자동 설정), `dilate` |
| 문서 찾기 | `findContours` → 면적 큰 순 → `approxPolyDP`로 사각형 근사 |
| 원근 보정 | `getPerspectiveTransform`, `warpPerspective` |
| 그림자 제거 | `dilate` + `medianBlur`로 배경 추정 후 `divide` |
| 스캔 효과 | `adaptiveThreshold`(흑백), `CLAHE`(컬러) |

## 한계

- 배경과 종이의 색이 비슷하거나 종이 모서리가 사진 밖으로 잘리면 문서를 못 찾을 수 있습니다. 이때는 경고를 띄우고 전체 사진에 보정만 적용합니다.
- 구겨지거나 휘어진 종이는 평면으로 완벽히 펴지지 않습니다.

## 참고 자료

- OpenCV 공식 문서 — Canny Edge Detection: https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
- OpenCV 공식 문서 — Contours: https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html
- OpenCV 공식 문서 — Geometric Transformations (원근 변환): https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html
- OpenCV 공식 문서 — Image Thresholding (적응형 이진화): https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
- Streamlit 공식 문서: https://docs.streamlit.io
- 코드 작성 시 AI 도구(Claude)의 도움을 받았습니다.

## 라이선스

MIT License
