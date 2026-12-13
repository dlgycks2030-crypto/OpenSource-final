"""펼친 문서를 스캔본처럼 보정하는 모듈."""

from __future__ import annotations

import cv2
import numpy as np

MODES = ("color", "gray", "bw")


def _remove_shadow(gray: np.ndarray) -> np.ndarray:
    """큰 블러로 배경 밝기를 추정해 나눠서 그림자·조명 얼룩을 없앤다."""
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
    return cv2.divide(gray, background, scale=255)


def enhance(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """보정 방식에 따라 이미지를 반환한다.

    - color: 색상 유지, 대비만 조금 올림 (CLAHE)
    - gray : 흑백 + 그림자 제거
    - bw   : 적응형 이진화로 깨끗한 흑백 스캔본
    """
    if mode not in MODES:
        raise ValueError(f"mode는 {MODES} 중 하나여야 합니다: {mode}")

    if mode == "color":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    flat = _remove_shadow(gray)
    if mode == "gray":
        return flat

    return cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )
