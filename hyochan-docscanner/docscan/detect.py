"""사진에서 문서(종이)의 네 꼭짓점을 찾는 모듈."""

from __future__ import annotations

import cv2
import numpy as np

# 처리 속도를 위해 긴 변을 이 크기로 줄여서 윤곽을 찾는다.
DETECT_SIZE = 800


def _resize_for_detect(image: np.ndarray) -> tuple[np.ndarray, float]:
    """긴 변이 DETECT_SIZE가 되도록 줄인 이미지와 원본 대비 배율을 반환한다."""
    h, w = image.shape[:2]
    scale = DETECT_SIZE / max(h, w)
    if scale >= 1.0:
        return image.copy(), 1.0
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return small, scale


def order_points(pts: np.ndarray) -> np.ndarray:
    """네 점을 [왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래] 순서로 정렬한다."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)          # x + y
    d = np.diff(pts, axis=1)     # y - x
    ordered[0] = pts[np.argmin(s)]  # 왼쪽 위: x+y 최소
    ordered[2] = pts[np.argmax(s)]  # 오른쪽 아래: x+y 최대
    ordered[1] = pts[np.argmin(d)]  # 오른쪽 위: y-x 최소
    ordered[3] = pts[np.argmax(d)]  # 왼쪽 아래: y-x 최대
    return ordered


def find_document_corners(image: np.ndarray, min_area_ratio: float = 0.2) -> np.ndarray | None:
    """문서의 네 꼭짓점(원본 좌표)을 찾는다. 찾지 못하면 None을 반환한다.

    처리 순서: 축소 → 흑백 → 블러 → Canny 엣지 → 팽창 → 외곽선 → 사각형 근사
    min_area_ratio: 사진 전체 면적 대비 문서가 차지해야 하는 최소 비율
    """
    if image is None or image.size == 0:
        raise ValueError("빈 이미지입니다.")

    small, scale = _resize_for_detect(image)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 밝기에 따라 Canny 임계값을 자동으로 정한다.
    median = float(np.median(blurred))
    low = int(max(0, 0.66 * median))
    high = int(min(255, 1.33 * median))
    edges = cv2.Canny(blurred, low, high)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = small.shape[0] * small.shape[1] * min_area_ratio

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(contour) < min_area:
            break
        perimeter = cv2.arcLength(contour, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(contour, eps * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_points(approx.reshape(4, 2) / scale)
    return None
