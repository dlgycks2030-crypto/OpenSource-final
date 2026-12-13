"""Streamlit 웹 화면: 사진을 올리면 스캔본을 보여주고 내려받게 한다.

실행: python -m streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from docscan import scan

MODE_LABELS = {"bw": "흑백 스캔 (문서용)", "gray": "회색조 (그림자 제거)", "color": "컬러 (대비 보정)"}
SAMPLE = Path(__file__).parent / "samples" / "sample.jpg"


def to_rgb(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_bytes(image: np.ndarray, fmt: str) -> bytes:
    buf = io.BytesIO()
    pil = Image.fromarray(to_rgb(image))
    if fmt == "PDF":
        pil.convert("RGB").save(buf, "PDF", resolution=150)
    else:
        pil.save(buf, "PNG")
    return buf.getvalue()


st.set_page_config(page_title="DocScan 문서 스캐너", page_icon="📄", layout="wide")
st.title("📄 DocScan — OpenCV 문서 스캐너")
st.caption("종이를 찍은 사진을 올리면 문서 영역을 찾아 반듯하게 펴고 스캔본처럼 보정합니다.")

with st.sidebar:
    st.header("설정")
    mode = st.radio("보정 방식", list(MODE_LABELS), format_func=MODE_LABELS.get)
    use_sample = st.checkbox("예시 사진으로 해보기", value=False)

uploaded = st.file_uploader("문서 사진 업로드 (JPG/PNG)", type=["jpg", "jpeg", "png"])

image = None
if uploaded is not None:
    image = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("이미지를 읽을 수 없습니다. 다른 파일을 올려 주세요.")
elif use_sample and SAMPLE.exists():
    image = cv2.imread(str(SAMPLE))

if image is None:
    st.info("사진을 업로드하거나 사이드바에서 ‘예시 사진으로 해보기’를 선택하세요.")
    st.stop()

result = scan(image, mode)
if not result.found:
    st.warning("문서 테두리를 찾지 못해 전체 사진을 보정만 했습니다. 배경과 종이의 색 차이가 나도록 다시 찍어 보세요.")

left, right = st.columns(2)
left.subheader("원본 (찾은 테두리)")
left.image(to_rgb(result.preview), width="stretch")
right.subheader("스캔 결과")
right.image(to_rgb(result.scanned), width="stretch")

c1, c2 = st.columns(2)
c1.download_button("PNG로 저장", to_bytes(result.scanned, "PNG"), "scanned.png", "image/png")
c2.download_button("PDF로 저장", to_bytes(result.scanned, "PDF"), "scanned.pdf", "application/pdf")
